package com.lucagrillo.glitchrag.data

import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.client.request.HttpRequestData
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpMethod
import io.ktor.http.HttpStatusCode
import io.ktor.http.content.TextContent
import io.ktor.http.headersOf
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class GlitchRagApiTest {

    private val requests = mutableListOf<HttpRequestData>()

    private fun apiReturning(status: HttpStatusCode, body: String, contentType: ContentType = ContentType.Application.Json): GlitchRagApi {
        val engine = MockEngine { request ->
            requests += request
            respond(body, status, headersOf(HttpHeaders.ContentType, contentType.toString()))
        }
        return GlitchRagApi(createHttpClient(engine), "http://test/")
    }

    private fun fixture(name: String): String =
        requireNotNull(javaClass.classLoader?.getResource(name)) { "Missing test resource $name" }.readText()

    @Test
    fun `parses a response with the server's field names`() {
        val response = runBlocking { apiReturning(HttpStatusCode.OK, fixture("ask_response.json")).ask("Datamosh è gratuito?") }

        assertTrue(response.answer.startsWith("Sì"))
        assertEquals(4, response.citations.size)
        assertEquals(listOf("eeee00000009"), response.invalidCitationIds)
        assertEquals(3, response.retrievedIds.size)
        assertEquals("gemini-3.5-flash-lite", response.model)
        assertEquals(listOf("search_sources"), response.toolsUsed)

        val doc = response.citations[0]
        assertEquals(CitationKind.DOC, doc.kind)
        assertEquals("effects.md", doc.source)
        assertEquals("Effects > Example", doc.section)
        assertNull(doc.rating)

        val review = response.citations[2]
        assertEquals(CitationKind.REVIEW, review.kind)
        assertEquals(3, review.rating)
        assertEquals("2025-11", review.month)
        assertNull(review.source)
    }

    @Test
    fun `sends the question as a JSON POST to the agent`() {
        runBlocking { apiReturning(HttpStatusCode.OK, fixture("ask_response.json")).ask("Datamosh è gratuito?") }

        val request = requests.single()
        assertEquals(HttpMethod.Post, request.method)
        assertEquals("http://test/agent", request.url.toString())
        val body = Json.parseToJsonElement((request.body as TextContent).text)
        assertEquals(buildJsonObject { put("question", "Datamosh è gratuito?") }, body)
    }

    @Test
    fun `ignores fields the app does not know yet`() {
        val withExtra = fixture("ask_response.json").replaceFirst("{", "{\"latency_ms\": 1400,")

        val response = runBlocking { apiReturning(HttpStatusCode.OK, withExtra).ask("q?") }

        assertEquals(4, response.citations.size)
    }

    @Test
    fun `turns an API error into ApiException with its detail`() {
        val api = apiReturning(HttpStatusCode.TooManyRequests, """{"detail": "LLM rate limit exceeded, retry later"}""")

        val error = assertThrows(ApiException::class.java) { runBlocking { api.ask("q?") } }

        assertEquals(429, error.status)
        assertEquals("LLM rate limit exceeded, retry later", error.detail)
    }

    @Test
    fun `leaves detail empty when the error body has no string detail`() {
        val validation = apiReturning(HttpStatusCode.UnprocessableEntity, """{"detail": [{"msg": "too short"}]}""")
        val html = apiReturning(HttpStatusCode.Forbidden, "<html>Forbidden</html>", ContentType.Text.Html)

        val validationError = assertThrows(ApiException::class.java) { runBlocking { validation.ask("q?") } }
        val htmlError = assertThrows(ApiException::class.java) { runBlocking { html.ask("q?") } }

        assertEquals(422, validationError.status)
        assertNull(validationError.detail)
        assertEquals(403, htmlError.status)
        assertNull(htmlError.detail)
    }
}
