using ClassIsland.Core.Abstractions.Services.NotificationProviders;
using ClassIsland.Core.Attributes;

namespace ClassIsland.RandomPickerPRO.Services;

/// <summary>
/// RandomPickerPRO 的提醒提供方。
/// </summary>
/// <remarks>
/// <c>INotificationHostService.ShowNotification</c> 是 internal 的，插件够不着；
/// 走 <see cref="NotificationProviderBase"/> 注册成一个提醒提供方，
/// 就能拿到公开的 <c>ShowNotification</c>，抽到人之后把名字推到主界面那条上。
/// 注册之后它也会出现在「设置 → 提醒」里，可以单独调音效、特效这些。
/// </remarks>
[NotificationProviderInfo("C082F3FA-C218-4F49-A271-3811482E40CB", "RandomPickerPRO", "",
    "抽到人之后在主界面上显示名字。")]
public class PickerNotificationProvider : NotificationProviderBase
{
}
