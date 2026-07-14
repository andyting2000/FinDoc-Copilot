export function hydrateChatSession(session, documentsById) {
  const document = session.document_id ? documentsById.get(session.document_id) || null : null;
  return {
    id: session.id,
    title: session.title || "New chat",
    document,
    documentName: document?.filename || session.documentName || "",
    status: session.status || "idle",
  };
}
