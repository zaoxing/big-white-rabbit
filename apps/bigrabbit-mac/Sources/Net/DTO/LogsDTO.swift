// GET /admin/api/logs: the tail of the server's in-process log buffer.

import Foundation

struct LogsDTO: Codable, Equatable, Sendable {
    /// The requested lines as one newline-joined string, newest last.
    let logs: String
    /// Lines currently held in the buffer (at most 2,000).
    let totalLines: Int
}
