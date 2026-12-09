package com.lucagrillo.glitchrag.ask

import androidx.annotation.StringRes
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.LinkAnnotation
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLinkStyles
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.withLink
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.lucagrillo.glitchrag.R
import com.lucagrillo.glitchrag.data.AskResponse
import com.lucagrillo.glitchrag.data.Citation
import com.lucagrillo.glitchrag.data.CitationKind
import com.lucagrillo.glitchrag.ui.theme.GlitchRAGTheme

@Composable
fun AskRoute(viewModel: AskViewModel, modifier: Modifier = Modifier) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    AskScreen(state = state, onSubmit = viewModel::submit, modifier = modifier)
}

/** Stateless, so previews and UI tests can drive it with any [AskUiState]. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AskScreen(state: AskUiState, onSubmit: (String) -> Unit, modifier: Modifier = Modifier) {
    var question by rememberSaveable { mutableStateOf("") }
    // Index into the current answer's citations; null when the sheet is closed.
    var openCitation by remember { mutableStateOf<Int?>(null) }
    val keyboard = LocalSoftwareKeyboardController.current
    val canSend = isValidQuestion(question) && state !is AskUiState.Loading
    val send = {
        keyboard?.hide()
        onSubmit(question)
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        OutlinedTextField(
            value = question,
            onValueChange = { question = it },
            label = { Text(stringResource(R.string.question_label)) },
            maxLines = 4,
            keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
            keyboardActions = KeyboardActions(onSend = { if (canSend) send() }),
            modifier = Modifier.fillMaxWidth(),
        )
        Button(onClick = send, enabled = canSend, modifier = Modifier.align(Alignment.End)) {
            Text(stringResource(R.string.ask))
        }

        when (state) {
            AskUiState.Idle -> Text(
                stringResource(R.string.idle_hint),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            is AskUiState.Loading -> Row(
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.dp)
                Text(stringResource(R.string.loading))
            }
            is AskUiState.Error -> Column {
                Text(stringResource(state.reason.messageRes()), color = MaterialTheme.colorScheme.error)
                TextButton(onClick = { onSubmit(state.question) }) { Text(stringResource(R.string.retry)) }
            }
            is AskUiState.Success -> AnswerContent(state.response, onCitationClick = { openCitation = it })
        }
    }

    val citations = (state as? AskUiState.Success)?.response?.citations.orEmpty()
    val index = openCitation
    if (index != null && index in citations.indices) {
        ModalBottomSheet(onDismissRequest = { openCitation = null }) {
            CitationDetail(number = index + 1, citation = citations[index])
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun AnswerContent(response: AskResponse, onCitationClick: (Int) -> Unit) {
    val parts = remember(response) { splitAnswer(response.answer, response.citations) }
    val linkStyle = TextLinkStyles(SpanStyle(color = MaterialTheme.colorScheme.primary, fontWeight = FontWeight.SemiBold))
    val invalidStyle = SpanStyle(color = MaterialTheme.colorScheme.error)
    val answer = buildAnnotatedString {
        for (part in parts) {
            when (part) {
                is AnswerPart.Text -> append(part.text)
                is AnswerPart.Marker -> {
                    append("[")
                    part.numbers.forEachIndexed { i, number ->
                        if (i > 0) append(", ")
                        if (number == null) {
                            withStyle(invalidStyle) { append("?") }
                        } else {
                            withLink(LinkAnnotation.Clickable("citation-$number", linkStyle) { onCitationClick(number - 1) }) {
                                append(number.toString())
                            }
                        }
                    }
                    append("]")
                }
            }
        }
    }

    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text(answer, style = MaterialTheme.typography.bodyLarge)

        if (response.invalidCitationIds.isNotEmpty()) {
            val count = response.invalidCitationIds.size
            Text(
                pluralStringResource(R.plurals.invalid_citations, count, count),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.error,
            )
        }

        if (response.citations.isNotEmpty()) {
            Text(stringResource(R.string.sources), style = MaterialTheme.typography.titleSmall)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                response.citations.forEachIndexed { i, citation ->
                    AssistChip(
                        onClick = { onCitationClick(i) },
                        label = { Text("${i + 1} · ${citation.shortLabel()}") },
                    )
                }
            }
        }

        val tools = response.toolsUsed.distinct().map { toolLabel(it) }
        Text(
            if (tools.isEmpty()) {
                stringResource(R.string.answered_by, response.model)
            } else {
                stringResource(R.string.answered_by_with_tools, response.model, tools.joinToString(", "))
            },
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun CitationDetail(number: Int, citation: Citation) {
    Column(
        modifier = Modifier
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 24.dp)
            .padding(bottom = 24.dp)
            .navigationBarsPadding(),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        val title = when (citation.kind) {
            CitationKind.DOC -> listOfNotNull(citation.source, citation.section).joinToString(" · ")
            CitationKind.REVIEW -> stringResource(R.string.review_title, citation.rating ?: 0, citation.month.orEmpty())
        }
        Text("$number · $title", style = MaterialTheme.typography.titleMedium)
        Text(citation.text, style = MaterialTheme.typography.bodyMedium)
    }
}

@Composable
private fun Citation.shortLabel(): String = when (kind) {
    // Sections look like "Glitch! Effects > Datamosh": the last level is enough for a chip.
    CitationKind.DOC -> section?.substringAfterLast(" > ") ?: source.orEmpty()
    CitationKind.REVIEW -> stringResource(R.string.review_label, rating ?: 0, month.orEmpty())
}

/** A readable name for a tool; an unknown one (a newer server) shows as sent. */
@Composable
private fun toolLabel(tool: String): String = when (tool) {
    "search_sources" -> stringResource(R.string.tool_search_sources)
    "effects_report" -> stringResource(R.string.tool_effects_report)
    else -> tool
}

@StringRes
private fun ErrorReason.messageRes(): Int = when (this) {
    ErrorReason.RateLimited -> R.string.error_rate_limited
    ErrorReason.Unauthorized -> R.string.error_unauthorized
    ErrorReason.ServerError -> R.string.error_server
    ErrorReason.Timeout -> R.string.error_timeout
    ErrorReason.Network -> R.string.error_network
}

private val previewResponse = AskResponse(
    answer = "Sì, l'effetto è incluso nella versione gratuita [d0c000000001]. " +
        "Alcuni utenti lo trovano lento sui video lunghi [aaaa00000001, eeee00000009].",
    citations = listOf(
        Citation("d0c000000001", CitationKind.DOC, "Invented doc chunk.", source = "effects.md", section = "Effects > Datamosh"),
        Citation("aaaa00000001", CitationKind.REVIEW, "Recensione inventata.", rating = 3, month = "2025-11"),
    ),
    invalidCitationIds = listOf("eeee00000009"),
    retrievedIds = listOf("aaaa00000001"),
    model = "gemini-3.5-flash-lite",
    toolsUsed = listOf("search_sources"),
)

@Preview(showBackground = true)
@Composable
private fun AskScreenSuccessPreview() {
    GlitchRAGTheme { AskScreen(AskUiState.Success("Datamosh è gratuito?", previewResponse), onSubmit = {}) }
}

@Preview(showBackground = true)
@Composable
private fun AskScreenErrorPreview() {
    GlitchRAGTheme { AskScreen(AskUiState.Error("Datamosh è gratuito?", ErrorReason.Unauthorized), onSubmit = {}) }
}
