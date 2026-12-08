package com.lucagrillo.glitchrag.ask

import com.lucagrillo.glitchrag.data.Citation

/** The answer split into plain text and citation markers, ready to render. */
sealed interface AnswerPart {
    data class Text(val text: String) : AnswerPart

    /**
     * One bracket group such as `[c7c55e09df0b, 59543350f835]`, as 1-based source numbers.
     * Null marks an id that matches no citation (the server lists it in invalid_citation_ids).
     */
    data class Marker(val numbers: List<Int?>) : AnswerPart
}

private val CITATION_GROUP = Regex("""\[\s*([0-9a-f]{12}(?:\s*,\s*[0-9a-f]{12})*)\s*]""")
private val CITATION_ID = Regex("[0-9a-f]{12}")

/**
 * Numbers follow the order of [citations], which the server builds in order of
 * first appearance in the answer, so the first source cited is 1.
 */
fun splitAnswer(answer: String, citations: List<Citation>): List<AnswerPart> {
    val numberById = citations.withIndex().associate { (index, citation) -> citation.id to index + 1 }
    val parts = mutableListOf<AnswerPart>()
    var textStart = 0
    for (match in CITATION_GROUP.findAll(answer)) {
        if (match.range.first > textStart) {
            parts += AnswerPart.Text(answer.substring(textStart, match.range.first))
        }
        val ids = CITATION_ID.findAll(match.groupValues[1]).map { it.value }
        parts += AnswerPart.Marker(ids.map { numberById[it] }.toList())
        textStart = match.range.last + 1
    }
    if (textStart < answer.length) parts += AnswerPart.Text(answer.substring(textStart))
    return parts
}
