package com.lucagrillo.glitchrag.data

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

/** Body of POST /ask. Server-side defaults (k, k_docs, mode) are left to the API. */
@Serializable
data class AskRequest(val question: String)

/** Mirrors `AgentAnswer` in app/agent.py (`AskResponse` of /ask plus the tools used). */
@Serializable
data class AskResponse(
    val answer: String,
    val citations: List<Citation>,
    @SerialName("invalid_citation_ids") val invalidCitationIds: List<String>,
    @SerialName("retrieved_ids") val retrievedIds: List<String>,
    val model: String,
    /** Empty from /ask, which has no tools. */
    @SerialName("tools_used") val toolsUsed: List<String> = emptyList(),
)

@Serializable
enum class CitationKind {
    @SerialName("doc") DOC,
    @SerialName("review") REVIEW,
}

/**
 * A source cited in the answer. Docs carry [source] and [section];
 * reviews carry [rating] (1-5 stars) and [month] ("YYYY-MM").
 */
@Serializable
data class Citation(
    val id: String,
    val kind: CitationKind,
    val text: String,
    val source: String? = null,
    val section: String? = null,
    val rating: Int? = null,
    val month: String? = null,
)
