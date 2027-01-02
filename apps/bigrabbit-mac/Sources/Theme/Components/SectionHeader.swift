// PR 3 — small uppercase section header used above every ListGroup.

import SwiftUI

struct SectionHeader<Trailing: View>: View {
    let title: String
    let subtitle: String?
    let trailing: Trailing

    @Environment(\.brTheme) private var theme

    init(
        _ title: String,
        subtitle: String? = nil,
        @ViewBuilder trailing: () -> Trailing = { EmptyView() }
    ) {
        self.title = title
        self.subtitle = subtitle
        self.trailing = trailing()
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 7) {
                    Capsule()
                        .fill(theme.accent)
                        .frame(width: 3, height: 13)
                    Text(title)
                        .font(.brDisplay(13.5, weight: .semibold))
                        .foregroundStyle(theme.text)
                }
                if let subtitle, !subtitle.isEmpty {
                    Text(subtitle)
                        .font(.brText(11.5))
                        .foregroundStyle(theme.textSecondary)
                        .padding(.leading, 10)
                }
            }
            Spacer(minLength: 0)
            trailing
        }
        // 28 = card gutter (14) + row inset (14): header text lines up with
        // the row text inside the ListGroup below, like System Settings.
        .padding(.horizontal, 18)
        .padding(.top, 20)
        .padding(.bottom, 8)
    }
}

extension SectionHeader where Trailing == EmptyView {
    init(_ title: String, subtitle: String? = nil) {
        self.title = title
        self.subtitle = subtitle
        self.trailing = EmptyView()
    }
}

#Preview("SectionHeader") {
    VStack(alignment: .leading, spacing: 8) {
        SectionHeader("Network")
        SectionHeader("System", subtitle: "Apple Silicon · macOS 15.2")
        SectionHeader("Active Models") {
            Text("3 / 5")
                .font(.brText(11))
                .foregroundStyle(.secondary)
        }
    }
    .padding(24)
    .frame(width: 480)
    .brThemed()
}
