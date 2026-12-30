// Validation for sampling-parameter text inputs. The text-field UX accepts
// any string, so the validator is the only thing standing between a slipped
// keystroke and an out-of-band patch hitting the server. These tests pin
// the documented ranges so a future widening/narrowing has to update them.

import XCTest
@testable import BigRabbit

final class SamplingValidatorTests: XCTestCase {

    // MARK: - Temperature (≥ 0)

    func testTemperatureEmptyIsNil() throws {
        XCTAssertNil(try SamplingValidator.temperature("").get())
        XCTAssertNil(try SamplingValidator.temperature("   ").get())
    }

    func testTemperatureAcceptsBoundary() throws {
        XCTAssertEqual(try SamplingValidator.temperature("0").get(), 0)
        XCTAssertEqual(try SamplingValidator.temperature("0.0").get(), 0)
        XCTAssertEqual(try SamplingValidator.temperature("2.5").get(), 2.5)
    }

    func testTemperatureRejectsNegative() {
        XCTAssertThrowsError(try SamplingValidator.temperature("-0.01").get())
    }

    func testTemperatureRejectsNonNumeric() {
        XCTAssertThrowsError(try SamplingValidator.temperature("hot").get())
    }

    // MARK: - Top P (0 < p ≤ 1)

    func testTopPEmptyIsNil() throws {
        XCTAssertNil(try SamplingValidator.topP("").get())
    }

    func testTopPAcceptsUpperBoundary() throws {
        XCTAssertEqual(try SamplingValidator.topP("1").get(), 1)
        XCTAssertEqual(try SamplingValidator.topP("0.95").get(), 0.95)
    }

    func testTopPRejectsZero() {
        // 0 would mean "no candidates pass the nucleus filter" — not valid.
        XCTAssertThrowsError(try SamplingValidator.topP("0").get())
    }

    func testTopPRejectsAboveOne() {
        XCTAssertThrowsError(try SamplingValidator.topP("1.01").get())
    }

    func testTopPRejectsNegative() {
        XCTAssertThrowsError(try SamplingValidator.topP("-0.1").get())
    }

    // MARK: - Top K (Z+)

    func testTopKEmptyIsNil() throws {
        XCTAssertNil(try SamplingValidator.topK("").get())
    }

    func testTopKAcceptsPositiveInteger() throws {
        XCTAssertEqual(try SamplingValidator.topK("1").get(), 1)
        XCTAssertEqual(try SamplingValidator.topK("20").get(), 20)
    }

    func testTopKRejectsZero() {
        XCTAssertThrowsError(try SamplingValidator.topK("0").get())
    }

    func testTopKRejectsNegative() {
        XCTAssertThrowsError(try SamplingValidator.topK("-3").get())
    }

    func testTopKRejectsFloat() {
        // 1.5 is not an integer — must reject so the int-typed patch stays honest.
        XCTAssertThrowsError(try SamplingValidator.topK("1.5").get())
    }

    func testTopKRejectsNonNumeric() {
        XCTAssertThrowsError(try SamplingValidator.topK("twenty").get())
    }

    // MARK: - Max Tokens (Z+)

    func testMaxTokensEmptyIsNil() throws {
        XCTAssertNil(try SamplingValidator.maxTokens("").get())
        XCTAssertNil(try SamplingValidator.maxTokens("  ").get())
    }

    func testMaxTokensAcceptsPositive() throws {
        XCTAssertEqual(try SamplingValidator.maxTokens("1").get(), 1)
        XCTAssertEqual(try SamplingValidator.maxTokens("4096").get(), 4096)
    }

    func testMaxTokensRejectsNonPositiveAndNonInteger() {
        // The server refuses a generation cap below 1.
        XCTAssertThrowsError(try SamplingValidator.maxTokens("0").get())
        XCTAssertThrowsError(try SamplingValidator.maxTokens("-5").get())
        XCTAssertThrowsError(try SamplingValidator.maxTokens("1.5").get())
        XCTAssertThrowsError(try SamplingValidator.maxTokens("many").get())
    }
}
