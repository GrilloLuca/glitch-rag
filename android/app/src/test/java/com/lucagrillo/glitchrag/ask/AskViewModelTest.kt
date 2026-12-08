package com.lucagrillo.glitchrag.ask

import com.lucagrillo.glitchrag.data.ApiException
import com.lucagrillo.glitchrag.data.AskResponse
import io.ktor.client.plugins.HttpRequestTimeoutException
import java.io.IOException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test

class AskViewModelTest {

    @get:Rule
    val mainDispatcher = MainDispatcherRule()

    private fun response(answer: String = "An answer.") =
        AskResponse(answer, emptyList(), emptyList(), emptyList(), "test-model")

    @Test
    fun `shows loading, then the answer, for the trimmed question`() = runTest {
        val asked = mutableListOf<String>()
        val viewModel = AskViewModel { question -> asked += question; response() }

        viewModel.submit("  Datamosh è gratuito?  ")
        assertEquals(AskUiState.Loading("Datamosh è gratuito?"), viewModel.state.value)

        advanceUntilIdle()
        assertEquals(AskUiState.Success("Datamosh è gratuito?", response()), viewModel.state.value)
        assertEquals(listOf("Datamosh è gratuito?"), asked)
    }

    @Test
    fun `maps each expected failure to its reason`() = runTest {
        val cases = listOf(
            ApiException(429, "LLM rate limit exceeded, retry later") to ErrorReason.RateLimited,
            ApiException(401, null) to ErrorReason.Unauthorized,
            ApiException(403, null) to ErrorReason.Unauthorized,
            ApiException(504, "LLM timeout") to ErrorReason.ServerError,
            HttpRequestTimeoutException("http://test/ask", 90_000L) to ErrorReason.Timeout,
            IOException("Connection refused") to ErrorReason.Network,
        )
        for ((error, expected) in cases) {
            val viewModel = AskViewModel { throw error }

            viewModel.submit("Datamosh è gratuito?")
            advanceUntilIdle()

            assertEquals("for $error", AskUiState.Error("Datamosh è gratuito?", expected), viewModel.state.value)
        }
    }

    @Test
    fun `does not call the API for a question outside the server's limits`() = runTest {
        var calls = 0
        val viewModel = AskViewModel { calls++; response() }

        viewModel.submit("  ab  ")
        viewModel.submit("x".repeat(QUESTION_MAX_LENGTH + 1))
        advanceUntilIdle()

        assertEquals(AskUiState.Idle, viewModel.state.value)
        assertEquals(0, calls)
    }

    @Test
    fun `a new question cancels the one in flight`() = runTest {
        val slowAnswer = CompletableDeferred<AskResponse>()
        var firstCancelled = false
        val viewModel = AskViewModel { question ->
            if (question == "first?") {
                try {
                    slowAnswer.await()
                } catch (e: CancellationException) {
                    firstCancelled = true
                    throw e
                }
            } else {
                response("Second answer.")
            }
        }

        viewModel.submit("first?")
        runCurrent()
        viewModel.submit("second?")
        advanceUntilIdle()
        slowAnswer.complete(response("Late first answer."))
        advanceUntilIdle()

        assertTrue(firstCancelled)
        assertEquals(AskUiState.Success("second?", response("Second answer.")), viewModel.state.value)
    }
}
