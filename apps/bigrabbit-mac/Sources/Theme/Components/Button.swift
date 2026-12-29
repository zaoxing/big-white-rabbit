// Button styles for primary / destructive / normal / plain.
//
// Use:
//   Button("Save") { … }
//     .buttonStyle(.br(.primary))
//
// primary / destructive / normal delegate to the native bordered styles so
// buttons share bezel metrics, fonts, and disabled/pressed treatment with
// the native fields and pickers they sit next to. plain stays a quiet
// custom label (text-colored, hover-highlight only) because the native
// borderless style would accent-tint the many icon-only row buttons.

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
            .controlSize(size == .small ? .small : .regular)
        switch kind {
        case .primary:
            button.buttonStyle(.borderedProminent)
        case .destructive:
            button.buttonStyle(.borderedProminent).tint(theme.redDot)
        case .normal:
            button.buttonStyle(.bordered)
        case .plain:
            button.buttonStyle(QuietButtonStyle(theme: theme, size: size))
        }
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
