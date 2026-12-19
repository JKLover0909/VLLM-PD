// Build the `/sources/preview` query for a citation without guessing its scope.
export function previewParams(source, { language = "vi" } = {}) {
  const mode = source?.mode === "research" ? "research" : "mkac";
  const scope = source?.source_scope === "upload" ? "upload" : "topic";
  const params = new URLSearchParams({
    mode,
    language: language === "ja" ? "ja" : "vi",
    session_id: String(source?.session_id || mode),
    source_scope: scope,
    file: String(source?.file || ""),
    page: String(source?.page || 1),
  });
  return `/sources/preview?${params}`;
}

export function isExternalSource(source) {
  return Boolean(source?.url && /^https?:\/\//i.test(source.url));
}
