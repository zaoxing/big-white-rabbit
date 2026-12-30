// GET /v1/safety/status — what the Safety screen shows.
//
// IDs, scores and reasons only: the server never includes prompt or reply
// text in a decision.

import Foundation

struct SafetyStatusDTO: Decodable, Equatable, Sendable {
    /// Safety was asked for at launch (`--safety on`), whether or not a
    /// covered model is loaded yet.
    let enabled: Bool
    /// "active" (replies are held until reviewed) or "monitor"; nil until a
    /// covered model is loaded.
    let mode: String?
    let probes: [String]
    let report: String?
    let models: [SafetyModelDTO]
    /// Outcome name -> request count, summed over loaded covered models.
    let requests: [String: Int]
    let toolCalls: [SafetyDecisionDTO]
    let replies: [SafetyDecisionDTO]
    /// False: a flagged tool call is still returned to the client.
    let blocksToolCalls: Bool
}

struct SafetyModelDTO: Decodable, Equatable, Sendable, Identifiable {
    let id: String
    let loaded: Bool
    let covered: Bool
    /// Why the model is not covered; nil when it is.
    let reason: String?
}

struct SafetyDecisionDTO: Decodable, Equatable, Sendable {
    let requestId: String?
    let toolCallId: String?
    let toolName: String?
    let status: String?
    let riskScore: Double?
    let recommendation: String?
    let reason: String?
}
