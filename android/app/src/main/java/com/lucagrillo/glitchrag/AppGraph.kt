package com.lucagrillo.glitchrag

import com.lucagrillo.glitchrag.data.GlitchRagApi
import com.lucagrillo.glitchrag.data.createHttpClient
import io.ktor.client.engine.okhttp.OkHttp

/** One HttpClient for the whole process, shared across Activity recreations. */
object AppGraph {
    val api: GlitchRagApi by lazy {
        GlitchRagApi(
            client = createHttpClient(OkHttp.create(), logging = BuildConfig.DEBUG),
            baseUrl = BuildConfig.API_BASE_URL,
        )
    }
}
