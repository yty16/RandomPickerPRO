using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace ClassIsland.RandomPickerPRO.Services;

/// <summary>一个人的姿态估计结果：17 个关键点 + 判定出的姿态标签。</summary>
/// <remarks>
/// 关键点编号和 YOLOv8-pose 一致（0 鼻、5/6 肩、11/12 髋 ...）。
/// 坐标已经还原到原画面像素，置信度低于阈值的点用 -1 标记。
/// </remarks>
public sealed class PoseResult
{
    /// <summary>17 个点，每个是 (x, y, conf)；无效点为 (-1, -1, 0)。</summary>
    public required (float X, float Y, float Conf)[] Points { get; init; }

    /// <summary>这个人落在画面里的框（由姿态检测给出，用于和人脸框配对）。</summary>
    public required (float X, float Y, float W, float H) Box { get; init; }

    public float Score { get; init; }

    /// <summary>判定出的姿态（可多选，一个人可能既是低头又是趴桌）。</summary>
    public PoseKind Kinds { get; init; }

    public bool Has(PoseKind kind) => (Kinds & kind) != 0;
}

/// <summary>可优先抽取的姿态分类，按位组合。</summary>
[Flags]
public enum PoseKind
{
    None = 0,
    /// <summary>趴桌 / 睡觉：头部明显低于肩线，且头靠近人的下缘。</summary>
    Sleeping = 1,
    /// <summary>低头：头部低于肩线，但没到趴桌的程度。</summary>
    HeadDown = 2,
    /// <summary>躲藏：可见关键点很少（被桌沿/书本挡住）或身体蜷缩。</summary>
    Hiding = 4
}

/// <summary>
/// 基于 YOLOv8n-pose 的姿态识别。模型默认不随插件打包，第一次开启姿态功能时
/// 由 <see cref="EnsureModelAsync"/> 从镜像下载到插件配置目录，之后离线可用。
/// </summary>
internal sealed class PoseModel : IDisposable
{
    /// <summary>模型文件名（放插件配置目录，和设置/名单放一起）。</summary>
    public const string ModelFileName = "yolov8n-pose-int8.onnx";

    /// <summary>镜像下载地址（hf-mirror 国内可达）。int8 版约 3.7 MB。</summary>
    private static readonly string[] ModelUrls =
    [
        "https://hf-mirror.com/Xenova/yolov8n-pose/resolve/main/onnx/model_int8.onnx",
        "https://hf-mirror.com/Xenova/yolov8n-pose/resolve/main/onnx/model_quantized.onnx"
    ];

    public const int InputSize = 640;
    private const byte PadValue = 114;
    private const int NumKeyPoints = 17;
    /// <summary>输出通道：4 bbox + 1 conf + 17×3 keypoint = 56。</summary>
    private const int Stride = 56;

    private readonly InferenceSession _session;
    private readonly string _inputName;
    private readonly DenseTensor<float> _input = new(new[] { 1, 3, InputSize, InputSize });
    private readonly NamedOnnxValue[] _inputs;

    private PoseModel(InferenceSession session, string inputName)
    {
        _session = session;
        _inputName = inputName;
        _inputs = [NamedOnnxValue.CreateFromTensor(_inputName, _input)];
    }

    /// <summary>模型是否已经在配置目录里。</summary>
    public static bool IsModelPresent(string configFolder) =>
        File.Exists(Path.Combine(configFolder, ModelFileName));

    /// <summary>
    /// 确保模型存在：没有就从镜像下载。返回是否可用。
    /// </summary>
    /// <param name="configFolder">插件配置目录（可写）。</param>
    /// <param name="progress">可选的进度回调，0~1。</param>
    public static async Task<bool> EnsureModelAsync(string configFolder,
        IProgress<double>? progress = null, CancellationToken ct = default)
    {
        var path = Path.Combine(configFolder, ModelFileName);
        if (File.Exists(path) && new FileInfo(path).Length > 1_000_000)
        {
            progress?.Report(1);
            return true;
        }

        Directory.CreateDirectory(configFolder);
        var temp = path + ".download";
        // 轮换镜像：一个不通就试下一个。都不通返回 false，照常可以用其它功能。
        foreach (var url in ModelUrls)
        {
            try
            {
                using var client = new HttpClient { Timeout = TimeSpan.FromMinutes(3) };
                using var response = await client.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, ct);
                response.EnsureSuccessStatusCode();

                var total = response.Content.Headers.ContentLength ?? 3_755_740L;
                await using var source = await response.Content.ReadAsStreamAsync(ct);
                await using (var target = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None,
                                 81920, true))
                {
                    var buffer = new byte[81920];
                    long readTotal = 0;
                    int read;
                    while ((read = await source.ReadAsync(buffer, ct)) > 0)
                    {
                        await target.WriteAsync(buffer.AsMemory(0, read), ct);
                        readTotal += read;
                        progress?.Report(Math.Clamp((double)readTotal / total, 0, 1));
                    }
                }

                if (new FileInfo(temp).Length < 1_000_000)
                {
                    File.Delete(temp);
                    continue;
                }

                File.Move(temp, path, true);
                progress?.Report(1);
                return true;
            }
            catch (Exception)
            {
                try { File.Delete(temp); } catch (Exception) { /* 删不掉就算了 */ }
            }
        }

        return false;
    }

    /// <summary>加载模型。原生库解析已由 FaceModel.EnsureNativeResolvable 挂好（同一程序集）。</summary>
    public static PoseModel Load(string configFolder)
    {
        var path = Path.Combine(configFolder, ModelFileName);
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"姿态模型不存在：{path}");
        }

        var options = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            IntraOpNumThreads = Math.Clamp(Environment.ProcessorCount / 2, 1, 4),
            InterOpNumThreads = 1
        };
        var session = new InferenceSession(path, options);
        var inputName = session.InputMetadata.Keys.First();
        FaceModel.EnsureNativeResolvableSafe(configFolder);
        return new PoseModel(session, inputName);
    }

    /// <summary>
    /// 在一帧 BGRA 画面里估计所有人姿态。
    /// </summary>
    public List<PoseResult> Detect(byte[] bgra, int width, int height, float confThreshold = 0.5f,
        float kpThreshold = 0.45f)
    {
        var zoom = Math.Min(InputSize / (double)width, InputSize / (double)height);
        var fitW = Math.Max(1, (int)Math.Round(width * zoom));
        var fitH = Math.Max(1, (int)Math.Round(height * zoom));
        var padX = (InputSize - fitW) / 2;
        var padY = (InputSize - fitH) / 2;

        FillInput(bgra, width, height, fitW, fitH, padX, padY);

        using var results = _session.Run(_inputs);
        var output = results[0].AsTensor<float>();
        return Decode(output, confThreshold, kpThreshold, padX, padY, zoom);
    }

    /// <summary>letterbox + BGR planar + 归一化到 0~1（YOLO 标准要求）。</summary>
    private void FillInput(byte[] bgra, int srcW, int srcH, int fitW, int fitH, int padX, int padY)
    {
        var span = _input.Buffer.Span;
        const int plane = InputSize * InputSize;
        // 补边填中性灰，归一化后约 114/255。
        span.Fill(PadValue / 255f);

        var xRatio = srcW / (double)fitW;
        var yRatio = srcH / (double)fitH;
        for (var y = 0; y < fitH; y++)
        {
            var fy = (y + 0.5) * yRatio - 0.5;
            var y0 = (int)Math.Floor(fy);
            var wy = fy - y0;
            y0 = Math.Clamp(y0, 0, srcH - 1);
            var y1 = Math.Min(y0 + 1, srcH - 1);
            var dstRow = (y + padY) * InputSize + padX;
            var srcRow0 = y0 * srcW;
            var srcRow1 = y1 * srcW;

            for (var x = 0; x < fitW; x++)
            {
                var fx = (x + 0.5) * xRatio - 0.5;
                var x0 = (int)Math.Floor(fx);
                var wx = fx - x0;
                x0 = Math.Clamp(x0, 0, srcW - 1);
                var x1 = Math.Min(x0 + 1, srcW - 1);

                var a = (srcRow0 + x0) * 4;
                var b = (srcRow0 + x1) * 4;
                var c = (srcRow1 + x0) * 4;
                var d = (srcRow1 + x1) * 4;
                var i = dstRow + x;
                for (var ch = 0; ch < 3; ch++)
                {
                    var top = bgra[a + ch] + (bgra[b + ch] - bgra[a + ch]) * wx;
                    var bottom = bgra[c + ch] + (bgra[d + ch] - bgra[c + ch]) * wx;
                    // 原图是 BGRA，ch=0 蓝、1 绿、2 红；这里保持 BGR 顺序即可。
                    span[(2 - ch) * plane + i] = (float)((top + (bottom - top) * wy) / 255.0);
                }
            }
        }
    }

    private static List<PoseResult> Decode(Tensor<float> output, float confThreshold, float kpThreshold,
        int padX, int padY, double zoom)
    {
        var result = new List<PoseResult>();
        var anchors = output.Dimensions[2]; // 8400
        for (var a = 0; a < anchors; a++)
        {
            var score = output[0, 4, a];
            if (score < confThreshold)
            {
                continue;
            }

            var cx = output[0, 0, a];
            var cy = output[0, 1, a];
            var bw = output[0, 2, a];
            var bh = output[0, 3, a];

            var points = new (float X, float Y, float Conf)[NumKeyPoints];
            for (var k = 0; k < NumKeyPoints; k++)
            {
                var baseCh = 5 + k * 3;
                var conf = output[0, baseCh + 2, a];
                if (conf < kpThreshold)
                {
                    points[k] = (-1, -1, 0);
                    continue;
                }
                var px = (float)((output[0, baseCh, a] - padX) / zoom);
                var py = (float)((output[0, baseCh + 1, a] - padY) / zoom);
                points[k] = (px, py, conf);
            }

            var box = (
                X: (float)((cx - bw / 2 - padX) / zoom),
                Y: (float)((cy - bh / 2 - padY) / zoom),
                W: (float)(bw / zoom),
                H: (float)(bh / zoom));

            var pose = Classify(points, box);
            result.Add(new PoseResult
            {
                Points = points,
                Box = box,
                Score = score,
                Kinds = pose
            });
        }

        return result;
    }

    /// <summary>
    /// 按关键点几何关系判定姿态。只用相对比例，和人在画面里的绝对位置无关。
    /// </summary>
    private static PoseKind Classify((float X, float Y, float Conf)[] p,
        (float X, float Y, float W, float H) box)
    {
        var kind = PoseKind.None;
        var nose = p[0];
        var lSh = p[5];
        var rSh = p[6];
        var lHip = p[11];
        var rHip = p[12];

        var shoulderVisible = lSh.Conf > 0 || rSh.Conf > 0;
        var shoulderY = shoulderVisible
            ? (lSh.Conf > 0 && rSh.Conf > 0 ? (lSh.Y + rSh.Y) / 2 : (lSh.Conf > 0 ? lSh.Y : rSh.Y))
            : float.NaN;
        var visible = p.Count(x => x.Conf > 0);

        // 躲藏：可见点很少（大半被桌沿/书本挡住），或者整个人很扁（蜷在桌下）。
        if (visible <= 7 || (box.H > 0 && box.H / Math.Max(1f, box.W) < 0.6f && visible <= 11))
        {
            kind |= PoseKind.Hiding;
        }

        if (nose.Conf > 0 && !float.IsNaN(shoulderY) && box.H > 0)
        {
            var headBelowShoulder = nose.Y - shoulderY;
            var rel = headBelowShoulder / box.H;
            // 头低于肩线到一定程度算低头；再深（接近髋部）算趴桌睡觉。
            if (rel > 0.02f)
            {
                kind |= PoseKind.HeadDown;
            }

            var hipY = lHip.Conf > 0 && rHip.Conf > 0 ? (lHip.Y + rHip.Y) / 2 :
                (lHip.Conf > 0 ? lHip.Y : rHip.Y);
            if (lHip.Conf > 0 || rHip.Conf > 0)
            {
                var headToHip = (hipY - shoulderY) / Math.Max(1f, box.H);
                // 头几乎垂到髋部高度 —— 趴桌。
                if (headToHip > 0 && rel / headToHip > 0.75f)
                {
                    kind |= PoseKind.Sleeping;
                }
            }
        }

        return kind;
    }

    public void Dispose() => _session.Dispose();
}
