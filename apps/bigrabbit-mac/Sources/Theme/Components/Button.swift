// Button styles for primary / destructive / normal / plain.
//
// Use:
//   Button("Save") { … }
//     .buttonStyle(.br(.primary))
//
// primary / destructive / normal are capsules in the app's own colours; plain
// is a quiet label (text-coloured, highlighted only while pressed) for the
// many icon-only row buttons.

import SwiftUI

struct BRButtonStyle: PrimitiveButtonStyle {
    enum Kind: Sendable { case primary, destructive, normal, plain }
    enum Size: Sendable { case small, regular }

    let kind: Kind
    let size: Size

    @Environment(\.brTheme) private var theme

    @ViewBuilder
    func makeBody(configuration: Configuration) -> some View {
        let button = Button(configuration)
        switch kind {
        case .primary:
            button.buttonStyle(PillButtonStyle(theme: theme, size: size, fill: theme.accent,
                                               label: theme.accentText, border: .clear))
        case .destructive:
            button.buttonStyle(PillButtonStyle(theme: theme, size: size, fill: theme.redDot,
                                               label: .white, border: .clear))
        case .normal:
            button.buttonStyle(PillButtonStyle(theme: theme, size: size, fill: theme.controlBg,
                                               label: theme.text, border: theme.groupBorder))
        case .plain:
            button.buttonStyle(QuietButtonStyle(theme: theme, size: size))
        }
    }
}

/// The app's own button: a filled capsule. Primary carries the brand violet.
private struct PillButtonStyle: ButtonStyle {
    let theme: BRTheme
    let size: BRButtonStyle.Size
    let fill: Color
    let label: Color
    let border: Color

    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.brText(size == .small ? 11.5 : 13, weight: .semibold))
            .lineLimit(1)
            .padding(.horizontal, size == .small ? 11 : 15)
            .padding(.vertical, size == .small ? 4.5 : 6.5)
            .foregroundStyle(label)
            .background(Capsule().fill(fill))
            .overlay(Capsule().strokeBorder(border, lineWidth: 1))
            .brightness(configuration.isPressed ? -0.06 : 0)
            .opacity(isEnabled ? 1.0 : 0.42)
            .contentShape(Capsule())
    }
}

/// The former custom "plain" rendering: label in text color, hover-style
/// highlight while pressed, dimmed when disabled.
private struct QuietButtonStyle: ButtonStyle {
    let theme: BRTheme
    let size: BRButtonStyle.Size

    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.brText(size == .small ? 11.5 : 13, weight: .medium))
            .padding(.horizontal, size == .small ? 10 : 12)
            .padding(.vertical, size == .small ? 4 : 6)
            .foregroundStyle(theme.text)
            .background(configuration.isPressed ? theme.hoverBg : Color.clear)
            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            .opacity(isEnabled ? (configuration.isPressed ? 0.78 : 1.0) : 0.45)
            .contentShape(Rectangle())
    }
}

extension PrimitiveButtonStyle where Self == BRButtonStyle {
    static func br(
        _ kind: BRButtonStyle.Kind = .normal,
        size: BRButtonStyle.Size = .regular
    ) -> BRButtonStyle {
        BRButtonStyle(kind: kind, size: size)
    }
}

#Preview("Buttons") {
    VStack(alignment: .leading, spacing: 14) {
        HStack(spacing: 8) {
            Button("Save") {}.buttonStyle(.br(.primary))
            Button("Save") {}.buttonStyle(.br(.normal))
            Button("Delete") {}.buttonStyle(.br(.destructive))
            Button("Cancel") {}.buttonStyle(.br(.plain))
        }
        HStack(spacing: 8) {
            Button("Load") {}.buttonStyle(.br(.primary, size: .small))
            Button("Unload") {}.buttonStyle(.br(.normal, size: .small))
            Button { } label: {
                Image(systemName: "trash")
            }.buttonStyle(.br(.plain, size: .small))
        }
    }
    .padding(24)
    .brThemed()
}
