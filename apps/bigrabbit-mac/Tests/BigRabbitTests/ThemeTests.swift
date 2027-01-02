import AppKit
import SwiftUI
import XCTest
@testable import BigRabbit

/// The palette is the app's own, so nothing here compares it with a system colour.
/// What must hold is that it can be read: every text colour against every surface it
/// is drawn on, in both appearances.
final class ThemeTests: XCTestCase {

    func testTextIsReadableOnTheCanvasAndOnCards() {
        for (name, theme) in [("light", BRTheme.light), ("dark", BRTheme.dark)] {
            for (surfaceName, surface) in [("canvas", theme.windowBg), ("card", theme.groupBg)] {
                XCTAssertGreaterThan(contrast(theme.text, on: surface), 7,
                                     "\(name): body text on the \(surfaceName)")
                XCTAssertGreaterThan(contrast(theme.textSecondary, on: surface), 4.5,
                                     "\(name): secondary text on the \(surfaceName)")
                // Tertiary is for hints and placeholders: large-text contrast is enough.
                XCTAssertGreaterThan(contrast(theme.textTertiary, on: surface), 3,
                                     "\(name): tertiary text on the \(surfaceName)")
            }
        }
    }

    func testButtonsAndStatusColoursAreReadable() {
        for (name, theme) in [("light", BRTheme.light), ("dark", BRTheme.dark)] {
            XCTAssertGreaterThan(contrast(theme.accentText, on: theme.accent), 4.5,
                                 "\(name): the primary button's label")
            XCTAssertGreaterThan(contrast(theme.text, on: theme.controlBg), 7,
                                 "\(name): the plain button's label")
            for (role, colour) in [("success", theme.successText), ("warning", theme.warningText),
                                   ("accent", theme.accent), ("error", theme.redDot)] {
                XCTAssertGreaterThan(contrast(colour, on: theme.groupBg), 3,
                                     "\(name): \(role) colour on a card")
            }
        }
    }

    func testTheRailAndTheServerCardCarryWhiteText() {
        let white = Color.white
        for theme in [BRTheme.light, BRTheme.dark] {
            XCTAssertGreaterThan(contrast(white, on: theme.sidebarBg), 10)
        }
        // The server card's text sits on the darker two thirds of its gradient.
        XCTAssertGreaterThan(contrast(BRTheme.onBrand.text, on: BRTheme.brandViolet), 4.5)
        XCTAssertGreaterThan(contrast(BRTheme.onBrand.accentText, on: BRTheme.onBrand.accent), 4.5)
    }

    func testCardsStandOffTheCanvas() {
        for theme in [BRTheme.light, BRTheme.dark] {
            XCTAssertNotEqual(luminance(theme.groupBg), luminance(theme.windowBg), accuracy: 0.004)
        }
    }

    // MARK: - WCAG contrast

    private func contrast(_ foreground: Color, on background: Color) -> Double {
        let a = luminance(foreground), b = luminance(background)
        return (max(a, b) + 0.05) / (min(a, b) + 0.05)
    }

    private func luminance(_ color: Color) -> Double {
        let c = NSColor(color).usingColorSpace(.sRGB)!
        func linear(_ v: CGFloat) -> Double {
            let v = Double(v)
            return v <= 0.03928 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
        }
        return 0.2126 * linear(c.redComponent) + 0.7152 * linear(c.greenComponent)
            + 0.0722 * linear(c.blueComponent)
    }
}
