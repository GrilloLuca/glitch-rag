package com.lucagrillo.glitchrag.ask

import com.lucagrillo.glitchrag.data.AskResponse
import com.lucagrillo.glitchrag.data.Citation
import com.lucagrillo.glitchrag.data.CitationKind
import com.lucagrillo.glitchrag.data.GlitchRagJson
import org.junit.Assert.assertEquals
import org.junit.Test

class AnswerPartsTest {

    private fun review(id: String) = Citation(id, CitationKind.REVIEW, "text", rating = 4, month = "2026-01")

    @Test
    fun `numbers the markers of a real response shape`() {
        val json = requireNotNull(javaClass.classLoader?.getResource("ask_response.json")).readText()
        val response = GlitchRagJson.decodeFromString(AskResponse.serializer(), json)

        val parts = splitAnswer(response.answer, response.citations)

        assertEquals(
            listOf(
                AnswerPart.Text("Sì, l'effetto è incluso nella versione gratuita "),
                AnswerPart.Marker(listOf(1, 2)),
                AnswerPart.Text(". Alcuni utenti lo trovano lento sui video lunghi "),
                AnswerPart.Marker(listOf(3)),
                AnswerPart.Text(" e chiedono più controllo sull'intensità "),
                AnswerPart.Marker(listOf(4, null)),
                AnswerPart.Text("."),
            ),
            parts,
        )
    }

    @Test
    fun `a source cited twice keeps its number`() {
        val parts = splitAnswer(
            "A [aaaa00000001]. B [bbbb00000002,aaaa00000001]",
            listOf(review("aaaa00000001"), review("bbbb00000002")),
        )

        assertEquals(AnswerPart.Marker(listOf(2, 1)), parts[3])
    }

    @Test
    fun `an answer without markers stays one text`() {
        assertEquals(
            listOf(AnswerPart.Text("Non ho trovato informazioni su questo.")),
            splitAnswer("Non ho trovato informazioni su questo.", emptyList()),
        )
    }
}
