package com.lucagrillo.glitchrag.data

import io.ktor.client.HttpClient
import io.ktor.client.call.body
import io.ktor.client.engine.HttpClientEngine
import io.ktor.client.plugins.HttpTimeout
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.client.plugins.logging.ANDROID
import io.ktor.client.plugins.logging.LogLevel
import io.ktor.client.plugins.logging.Logger
import io.ktor.client.plugins.logging.Logging
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.HttpResponse
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.contentType
import io.ktor.http.isSuccess
import io.ktor.serialization.kotlinx.json.json
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/** The API returned a non-2xx status. [detail] is FastAPI's `detail` when it is a plain string. */
class ApiException(val status: Int, val detail: String?) :
    Exception("HTTP $status: ${detail ?: "no detail"}")

/** Unknown fields are ignored, so new server fields don't break older app builds. */
val GlitchRagJson = Json { ignoreUnknownKeys = true }

/** Covers a Cloud Run cold start plus the server's 60 s LLM timeout. */
private const val REQUEST_TIMEOUT_MS = 90_000L

/**
 * [logging] prints method, URL and status only (LogLevel.INFO): bodies would put
 * review texts in logcat.
 */
fun createHttpClient(engine: HttpClientEngine, logging: Boolean = false): HttpClient = HttpClient(engine) {
    if (logging) {
        install(Logging) {
            logger = Logger.ANDROID
            level = LogLevel.INFO
        }
    }
    install(ContentNegotiation) { json(GlitchRagJson) }
    install(HttpTimeout) {
        requestTimeoutMillis = REQUEST_TIMEOUT_MS
        // Without this, OkHttp keeps its 10 s read timeout and a cold start fails first.
        socketTimeoutMillis = REQUEST_TIMEOUT_MS
    }
}

class GlitchRagApi(private val client: HttpClient, baseUrl: String) {
    private val baseUrl = baseUrl.trimEnd('/')

    /**
     * Asks the agent (/agent), which picks the RAG search or the per-effect figures.
     * Throws [ApiException] for HTTP errors; network failures surface as the engine's
     * IOException and timeouts as Ktor's timeout exceptions.
     */
    suspend fun ask(question: String): AskResponse {
        val response = client.post("$baseUrl/agent") {
            contentType(ContentType.Application.Json)
            setBody(AskRequest(question))
        }
        if (!response.status.isSuccess()) {
            throw ApiException(response.status.value, readDetail(response))
        }
        return response.body()
    }
}

/** FastAPI errors are {"detail": "..."}; validation errors (422) carry a list instead. */
private suspend fun readDetail(response: HttpResponse): String? {
    val element = runCatching { GlitchRagJson.parseToJsonElement(response.bodyAsText()) }.getOrNull()
    val detail = (element as? JsonObject)?.get("detail") as? JsonPrimitive
    return detail?.takeIf { it.isString }?.content
}
