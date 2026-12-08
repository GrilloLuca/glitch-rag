package com.lucagrillo.glitchrag.ask

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.lucagrillo.glitchrag.data.ApiException
import com.lucagrillo.glitchrag.data.AskResponse
import com.lucagrillo.glitchrag.data.GlitchRagApi
import io.ktor.client.network.sockets.ConnectTimeoutException
import io.ktor.client.network.sockets.SocketTimeoutException
import io.ktor.client.plugins.HttpRequestTimeoutException
import java.io.IOException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

/** Same bounds as `AskRequest.question` in app/rag.py, so the server never answers 422. */
const val QUESTION_MIN_LENGTH = 3
const val QUESTION_MAX_LENGTH = 500

fun isValidQuestion(question: String): Boolean =
    question.trim().length in QUESTION_MIN_LENGTH..QUESTION_MAX_LENGTH

sealed interface AskUiState {
    data object Idle : AskUiState
    data class Loading(val question: String) : AskUiState
    data class Success(val question: String, val response: AskResponse) : AskUiState
    data class Error(val question: String, val reason: ErrorReason) : AskUiState
}

/** The UI picks the message; the ViewModel only says what went wrong. */
enum class ErrorReason { RateLimited, Unauthorized, ServerError, Timeout, Network }

/**
 * Maps the failures we expect to a reason. Returns null for anything else,
 * so programming errors still crash instead of showing a generic message.
 * Timeouts are checked before IOException because Ktor's timeouts extend it.
 */
internal fun reasonFor(error: Throwable): ErrorReason? = when (error) {
    is ApiException -> when (error.status) {
        429 -> ErrorReason.RateLimited
        401, 403 -> ErrorReason.Unauthorized
        else -> ErrorReason.ServerError
    }
    is HttpRequestTimeoutException, is SocketTimeoutException, is ConnectTimeoutException -> ErrorReason.Timeout
    is IOException -> ErrorReason.Network
    else -> null
}

class AskViewModel(private val ask: suspend (String) -> AskResponse) : ViewModel() {

    private val _state = MutableStateFlow<AskUiState>(AskUiState.Idle)
    val state: StateFlow<AskUiState> = _state.asStateFlow()

    private var current: Job? = null

    /** Ignores invalid questions; a new question cancels the one in flight. */
    fun submit(question: String) {
        val trimmed = question.trim()
        if (!isValidQuestion(trimmed)) return

        current?.cancel()
        _state.value = AskUiState.Loading(trimmed)
        current = viewModelScope.launch {
            _state.value = try {
                AskUiState.Success(trimmed, ask(trimmed))
            } catch (e: Exception) {
                // CancellationException maps to null and is rethrown, as coroutines require.
                AskUiState.Error(trimmed, reasonFor(e) ?: throw e)
            }
        }
    }

    companion object {
        fun factory(api: GlitchRagApi): ViewModelProvider.Factory = viewModelFactory {
            initializer { AskViewModel(api::ask) }
        }
    }
}
