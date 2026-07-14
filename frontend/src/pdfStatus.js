export function isPdfInFlight(pdf) {
  return Boolean(pdf?.isPending) || pdf?.status === "queued" || pdf?.status === "processing";
}

export function isRagReadyPdf(pdf) {
  return !pdf?.isPending && pdf?.status === "indexed";
}

export function pdfStatusText(pdf, pageCountText = "") {
  if (pdf?.status === "queued") return "Queued";
  if (pdf?.status === "processing") return "Processing...";
  if (pdf?.status === "failed") {
    return `Failed: ${pdf.error_message || "Indexing failed"}`;
  }
  if (pdf?.status === "indexed") {
    return pageCountText ? `Indexed · ${pageCountText}` : "Indexed";
  }
  return "Unknown status";
}

export function validatePdfSelection(fileList) {
  const files = Array.from(fileList || []);
  return {
    pdfFiles: files.filter((file) => file.name.toLowerCase().endsWith(".pdf")),
    invalidFiles: files.filter((file) => !file.name.toLowerCase().endsWith(".pdf")),
  };
}
