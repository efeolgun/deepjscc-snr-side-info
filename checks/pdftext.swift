// Print the text of a PDF (macOS PDFKit). Used by scripts/build_report.py: swift checks/pdftext.swift FILE.pdf
import Foundation
import PDFKit

guard CommandLine.arguments.count == 2, let doc = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1])) else {
    FileHandle.standardError.write("usage: swift pdftext.swift FILE.pdf (file must be a readable PDF)\n".data(using: .utf8)!)
    exit(2)
}
print(doc.string ?? "")
