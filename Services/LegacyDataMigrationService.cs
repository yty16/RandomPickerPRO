using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;

namespace ClassIsland.RandomPickerPRO.Services;

/// <summary>
/// 从旧 id（<c>gordon.randompicker</c>）的插件目录把用户数据迁到新 id（<c>yty16.randompickerpro</c>）。
/// </summary>
/// <remarks>
/// 改 id 是为了让二次开发版和上游原版能同时安装。ClassIsland 按 manifest 的 id 分配插件
/// 配置目录，所以两份插件各有自己的 <c>Plugins/{id}/</c>；老用户的数据还留在旧目录里，
/// 得手动（或首次启动时自动）拷过来。
/// <para/>
/// <b>只复制、不移动、不删除</b>旧目录的任何东西——原版可能还在用。已经在新目录存在的
/// 文件默认跳过，避免把新插件跑出来的设置/记录又用旧数据盖掉。
/// <para/>
/// 迁移范围：名单 txt、settings.json（仅新目录没有时）、抽选记录 json/csv、照片目录。
/// </remarks>
public sealed class LegacyDataMigrationService
{
    /// <summary>旧插件 id（改 id 之前的身份）。</summary>
    public const string LegacyId = "gordon.randompicker";

    private readonly string _newConfigFolder;

    public LegacyDataMigrationService(string newConfigFolder)
    {
        _newConfigFolder = newConfigFolder;
    }

    /// <summary>新插件的配置目录（宿主给的）。</summary>
    public string NewConfigFolder => _newConfigFolder;

    /// <summary>推测的旧配置目录：与新目录同级、名字是旧 id。</summary>
    public string LegacyConfigFolder
    {
        get
        {
            var parent = Directory.GetParent(_newConfigFolder.TrimEnd(
                Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar))?.FullName;
            return string.IsNullOrEmpty(parent)
                ? string.Empty
                : Path.Combine(parent, LegacyId);
        }
    }

    /// <summary>旧目录是否存在。</summary>
    public bool LegacyFolderExists =>
        !string.IsNullOrEmpty(LegacyConfigFolder) && Directory.Exists(LegacyConfigFolder);

    /// <summary>迁移结果的一项：源文件、目标文件、是否会被跳过。</summary>
    public sealed record MigrationItem(string SourcePath, string TargetPath, bool WillSkip)
    {
        public string DisplayName => WillSkip ? Path.GetFileName(SourcePath) + "（已存在，跳过）"
            : Path.GetFileName(SourcePath);
    }

    /// <summary>
    /// 预览将要迁移的文件。旧目录不存在时返回空列表。
    /// </summary>
    public IReadOnlyList<MigrationItem> Preview()
    {
        if (!LegacyFolderExists)
        {
            return Array.Empty<MigrationItem>();
        }

        var result = new List<MigrationItem>();
        var legacy = LegacyConfigFolder;

        // 名单（所有名单档案文件，含 settings 里登记的和遗留的 txt）、设置、抽选记录。
        var files = new List<string>();
        files.AddRange(Directory.GetFiles(legacy, "*.txt", SearchOption.TopDirectoryOnly));
        foreach (var name in new[] { "settings.json", "抽选记录.json", "抽选记录.csv", "抽选记录_Excel.csv" })
        {
            var p = Path.Combine(legacy, name);
            if (File.Exists(p))
            {
                files.Add(p);
            }
        }

        foreach (var src in files.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            var target = Path.Combine(_newConfigFolder, Path.GetFileName(src));
            result.Add(new MigrationItem(src, target, File.Exists(target)));
        }

        // 照片目录整体作为一个预览项；只要目标目录已有任一文件就跳过整个目录。
        var photoSrc = Path.Combine(legacy, "照片");
        if (Directory.Exists(photoSrc))
        {
            var photoTarget = Path.Combine(_newConfigFolder, "照片");
            var anyTargetFile = Directory.Exists(photoTarget) &&
                                Directory.EnumerateFiles(photoTarget, "*", SearchOption.AllDirectories).Any();
            result.Add(new MigrationItem(photoSrc, photoTarget, anyTargetFile));
        }

        return result;
    }

    /// <summary>有没有实际要迁的东西（至少一项不会被跳过）。</summary>
    public bool HasPendingItems => Preview().Any(x => !x.WillSkip);

    /// <summary>
    /// 执行迁移。返回人类可读的结果摘要；<paramref name="copied"/> 回传实际复制的项数。
    /// </summary>
    public string Migrate(out int copied)
    {
        copied = 0;
        if (!LegacyFolderExists)
        {
            return $"没有找到旧插件目录：{LegacyConfigFolder}\n（没装过旧版，或者目录被改过，无需迁移）";
        }

        var sb = new StringBuilder();
        var items = Preview();
        if (items.Count == 0)
        {
            return $"旧目录里没找到可迁移的数据：{LegacyConfigFolder}";
        }

        try
        {
            Directory.CreateDirectory(_newConfigFolder);
            foreach (var item in items)
            {
                if (item.WillSkip)
                {
                    sb.AppendLine($"跳过　{Path.GetFileName(item.SourcePath)}（新目录已存在）");
                    continue;
                }

                try
                {
                    if (Directory.Exists(item.SourcePath))
                    {
                        CopyDirectory(item.SourcePath, item.TargetPath);
                    }
                    else if (File.Exists(item.SourcePath))
                    {
                        File.Copy(item.SourcePath, item.TargetPath, overwrite: false);
                    }
                    else
                    {
                        continue;
                    }

                    copied++;
                    sb.AppendLine($"已复制　{Path.GetFileName(item.SourcePath)}");
                }
                catch (Exception ex)
                {
                    sb.AppendLine($"失败　{Path.GetFileName(item.SourcePath)}：{ex.Message}");
                }
            }
        }
        catch (Exception ex)
        {
            sb.AppendLine($"迁移中断：{ex.Message}");
        }

        var skipped = items.Count(x => x.WillSkip);
        sb.AppendLine();
        sb.AppendLine($"完成：复制 {copied} 项，跳过 {skipped} 项。");
        sb.AppendLine("设置变更将在重启 ClassIsland 后完全生效；名单和记录已立即可用。");
        return sb.ToString();
    }

    /// <summary>
    /// 首次启动自动迁移：只有当新目录里还没有 settings.json 和任何名单时才做，
    /// 避免把新插件正在用的配置覆盖掉。返回是否真的迁移了。
    /// </summary>
    public bool TryAutoMigrateOnFirstRun()
    {
        if (!HasPendingItems)
        {
            return false;
        }

        var hasSettings = File.Exists(Path.Combine(_newConfigFolder, "settings.json"));
        var hasRoster = Directory.Exists(_newConfigFolder) &&
                        Directory.EnumerateFiles(_newConfigFolder, "*.txt", SearchOption.TopDirectoryOnly).Any();
        if (hasSettings || hasRoster)
        {
            return false;
        }

        Migrate(out var copied);
        return copied > 0;
    }

    private static void CopyDirectory(string source, string target)
    {
        Directory.CreateDirectory(target);
        foreach (var dir in Directory.GetDirectories(source, "*", SearchOption.AllDirectories))
        {
            Directory.CreateDirectory(Path.Combine(target, Path.GetRelativePath(source, dir)));
        }

        foreach (var file in Directory.GetFiles(source, "*", SearchOption.AllDirectories))
        {
            var dest = Path.Combine(target, Path.GetRelativePath(source, file));
            var destDir = Path.GetDirectoryName(dest);
            if (!string.IsNullOrEmpty(destDir))
            {
                Directory.CreateDirectory(destDir);
            }

            if (!File.Exists(dest))
            {
                File.Copy(file, dest, overwrite: false);
            }
        }
    }
}
