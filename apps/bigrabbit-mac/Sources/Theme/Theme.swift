// Design tokens for the app's windows.

import SwiftUI

// MARK: - Token table

struct BRTheme: Sendable {
    var isDark: Bool

    // Surfaces
    var windowBg: Color
    var sidebarBg: Color
    var sidebarBorder: Color
    var contentBg: Color
    var toolbarBg: Color
    var toolbarBorder: Color
    var groupBg: Color
    var groupBorder: Color
    var rowSep: Color
    var separator: Color

    // Text
    var text: Color
    var textSecondary: Color
    var textTertiary: Color

    // Accent + selection
    var accent: Color
    var accentSoft: Color
    var accentText: Color
    var selBg: Color
    var hoverBg: Color

    // Controls + inputs
    var controlBg: Color
    var controlBgHover: Color
    var glassBg: Color
    var glassBgStrong: Color
    var inputBg: Color
    var inputBorder: Color
    var inputBorderFocus: Color

    // Status
    var greenDot: Color
    var amberDot: Color
    var redDot: Color
    var blueDot: Color

    // Code + status backgrounds
    var codeBg: Color
    var warningBg: Color
    var warningText: Color
    var successBg: Color
    var successText: Color

    // Desktop wash gradient stops (radial background composed in PR 6's shell).
    var desktopWashTopLeft: Color
    var desktopWashBottomRight: Color
    var desktopWashBase: Color

    // Metrics
    let cornerRadius: CGFloat = 16
    let rowRadius: CGFloat = 10
    let groupHighlightTopOpacity: Double
    let groupShadowOpacity: Double
}

// The look is BigRabbit's own, not System Settings': a violet taken from the app icon, a
// tinted canvas with white cards on it, and a dark rail down the left in both
// appearances. Colours are fixed (not AppKit's dynamic ones) so the app reads the same
// whatever accent the user picked for the system; contrast is checked in ThemeTests.
extension BRTheme {
    /// The icon's purple, and the brighter violet controls use.
    static let brandDeep = Color(rgb24: 0x5B4B8A)
    static let brandViolet = Color(rgb24: 0x6B4FD8)
    static let brandVioletDark = Color(rgb24: 0xA897FF)

    static let light = BRTheme(
        isDark: false,
        windowBg: Color(rgb24: 0xF4F1FA),
        sidebarBg: Color(rgb24: 0x2A2040),
        sidebarBorder: Color.black(0.20),
        contentBg: Color(rgb24: 0xF4F1FA),
        toolbarBg: Color(rgb24: 0xF4F1FA),
        toolbarBorder: Color(rgb24: 0x5B4B8A, opacity: 0.12),
        groupBg: Color.white,
        groupBorder: Color(rgb24: 0x5B4B8A, opacity: 0.13),
        rowSep: Color(rgb24: 0x5B4B8A, opacity: 0.10),
        separator: Color(rgb24: 0x5B4B8A, opacity: 0.14),
        text: Color(rgb24: 0x1E1A2B),
        textSecondary: Color(rgb24: 0x5F5977),
        textTertiary: Color(rgb24: 0x8E88A6),
        accent: brandViolet,
        accentSoft: brandViolet.opacity(0.12),
        accentText: .white,
        selBg: brandViolet.opacity(0.14),
        hoverBg: Color(rgb24: 0x5B4B8A, opacity: 0.08),
        controlBg: Color(rgb24: 0xECE8F6),
        controlBgHover: Color(rgb24: 0xE2DCF2),
        glassBg: Color.white.opacity(0.72),
        glassBgStrong: Color.white,
        inputBg: Color.white,
        inputBorder: Color(rgb24: 0x5B4B8A, opacity: 0.22),
        inputBorderFocus: brandViolet,
        greenDot: Color(rgb24: 0x1FA971),
        amberDot: Color(rgb24: 0xD98A0B),
        redDot: Color(rgb24: 0xD9415B),
        blueDot: brandViolet,
        codeBg: Color(rgb24: 0x5B4B8A, opacity: 0.07),
        warningBg: Color(rgb24: 0xD98A0B, opacity: 0.14),
        warningText: Color(rgb24: 0xA86700),
        successBg: Color(rgb24: 0x1FA971, opacity: 0.14),
        successText: Color(rgb24: 0x137A50),
        desktopWashTopLeft: brandViolet.opacity(0.10),
        desktopWashBottomRight: Color(rgb24: 0xF2A7C0, opacity: 0.10),
        desktopWashBase: Color(rgb24: 0xF4F1FA),
        groupHighlightTopOpacity: 0.0,
        groupShadowOpacity: 0.07
    )

    static let dark = BRTheme(
        isDark: true,
        windowBg: Color(rgb24: 0x15121E),
        sidebarBg: Color(rgb24: 0x0E0C15),
        sidebarBorder: Color.white(0.06),
        contentBg: Color(rgb24: 0x15121E),
        toolbarBg: Color(rgb24: 0x15121E),
        toolbarBorder: Color.white(0.07),
        groupBg: Color(rgb24: 0x1F1B2D),
        groupBorder: Color.white(0.07),
        rowSep: Color.white(0.07),
        separator: Color.white(0.09),
        text: Color(rgb24: 0xEDEAF7),
        textSecondary: Color(rgb24: 0xAAA4C2),
        textTertiary: Color(rgb24: 0x7B7594),
        accent: brandVioletDark,
        accentSoft: brandVioletDark.opacity(0.18),
        accentText: Color(rgb24: 0x15121E),
        selBg: brandVioletDark.opacity(0.20),
        hoverBg: Color.white(0.07),
        controlBg: Color(rgb24: 0x2B2640),
        controlBgHover: Color(rgb24: 0x362F52),
        glassBg: Color(rgb24: 0x1F1B2D, opacity: 0.72),
        glassBgStrong: Color(rgb24: 0x1F1B2D),
        inputBg: Color(rgb24: 0x120F1A),
        inputBorder: Color.white(0.14),
        inputBorderFocus: brandVioletDark,
        greenDot: Color(rgb24: 0x4AD69A),
        amberDot: Color(rgb24: 0xF2B544),
        redDot: Color(rgb24: 0xFF6B84),
        blueDot: brandVioletDark,
        codeBg: Color.white(0.06),
        warningBg: Color(rgb24: 0xF2B544, opacity: 0.16),
        warningText: Color(rgb24: 0xF2B544),
        successBg: Color(rgb24: 0x4AD69A, opacity: 0.16),
        successText: Color(rgb24: 0x4AD69A),
        desktopWashTopLeft: brandVioletDark.opacity(0.10),
        desktopWashBottomRight: Color(rgb24: 0xF2A7C0, opacity: 0.05),
        desktopWashBase: Color(rgb24: 0x15121E),
        groupHighlightTopOpacity: 0.0,
        groupShadowOpacity: 0.30
    )
}

extension BRTheme {
    /// For content that sits ON the brand colour (the server card): white text, glassy
    /// controls, and a white primary button with the brand's ink.
    static let onBrand: BRTheme = {
        var t = BRTheme.dark
        t.text = .white
        t.textSecondary = Color.white(0.78)
        t.textTertiary = Color.white(0.60)
        t.accent = .white
        t.accentText = brandDeep
        t.accentSoft = Color.white(0.18)
        t.controlBg = Color.white(0.16)
        t.controlBgHover = Color.white(0.24)
        t.groupBorder = Color.white(0.26)
        t.successBg = Color.white(0.16)
        t.successText = .white
        t.warningBg = Color.white(0.16)
        t.warningText = .white
        t.blueDot = .white
        t.redDot = Color(rgb24: 0xFF6B84)
        return t
    }()
}

// MARK: - Environment

private struct BRThemeKey: EnvironmentKey {
    static let defaultValue: BRTheme = .light
}

extension EnvironmentValues {
    var brTheme: BRTheme {
        get { self[BRThemeKey.self] }
        set { self[BRThemeKey.self] = newValue }
    }
}

private struct BRThemeBinder: ViewModifier {
    @Environment(\.colorScheme) private var scheme
    func body(content: Content) -> some View {
        content.environment(\.brTheme, scheme == .dark ? .dark : .light)
    }
}

extension View {
    /// Resolves `\.brTheme` from the current `\.colorScheme`. Apply once at
    /// the AppView shell (PR 6) so every descendant primitive reads the right
    /// palette without explicit prop-drilling.
    func brThemed() -> some View { modifier(BRThemeBinder()) }
}

// MARK: - Control metrics

/// Standard widths for trailing controls (text inputs, selects) in settings
/// rows. Every `TextInput`/`Popup` picks the smallest token that fits its
/// content instead of hand-tuning a per-row width, so control edges line up
/// between rows and across screens.
extension CGFloat {
    /// Bare numbers: ports, counts, factors.
    static let controlNarrow: CGFloat = 90
    /// Numbers with a suffix or stepper, short enum selects.
    static let controlCompact: CGFloat = 130
    /// Names, keys, typical selects.
    static let controlMedium: CGFloat = 220
    /// Paths, URLs, model-id selects.
    static let controlWide: CGFloat = 320
}

// MARK: - Color helpers

extension Color {
    /// One colour per appearance, for the few places with no `\.brTheme` to read (static
    /// style tables such as the welcome window's).
    static func adaptive(light: Color, dark: Color) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            let isDark = appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
            return NSColor(isDark ? dark : light)
        })
    }

    /// Solid black with the given opacity. Mirrors JSX `rgba(0,0,0,X)`.
    static func black(_ alpha: Double) -> Color {
        Color(.sRGB, white: 0, opacity: alpha)
    }

    /// Solid white with the given opacity. Mirrors JSX `rgba(255,255,255,X)`.
    static func white(_ alpha: Double) -> Color {
        Color(.sRGB, white: 1, opacity: alpha)
    }

    /// Construct from packed 24-bit RGB hex, e.g. `Color(rgb24: 0x007AFF)`.
    init(rgb24: UInt32, opacity: Double = 1.0) {
        let r = Double((rgb24 >> 16) & 0xFF) / 255
        let g = Double((rgb24 >> 8) & 0xFF) / 255
        let b = Double(rgb24 & 0xFF) / 255
        self.init(.sRGB, red: r, green: g, blue: b, opacity: opacity)
    }
}

// MARK: - Typography conveniences

extension Font {
    /// SF Pro Text-y body. macOS picks the right SF variant automatically by size.
    static func brText(_ size: CGFloat, weight: Font.Weight = .regular) -> Font {
        .system(size: size, weight: weight)
    }
    /// Display weight for headlines (size auto-promotes on macOS at ≥ 20pt).
    static func brDisplay(_ size: CGFloat, weight: Font.Weight = .semibold) -> Font {
        .system(size: size, weight: weight, design: .rounded)
    }
    /// Monospaced (SF Mono fallback chain).
    static func brMono(_ size: CGFloat, weight: Font.Weight = .regular) -> Font {
        .system(size: size, weight: weight, design: .monospaced)
    }
}
