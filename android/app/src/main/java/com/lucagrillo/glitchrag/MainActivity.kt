package com.lucagrillo.glitchrag

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Scaffold
import androidx.compose.ui.Modifier
import androidx.lifecycle.viewmodel.compose.viewModel
import com.lucagrillo.glitchrag.ask.AskRoute
import com.lucagrillo.glitchrag.ask.AskViewModel
import com.lucagrillo.glitchrag.ui.theme.GlitchRAGTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            GlitchRAGTheme {
                Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
                    val askViewModel: AskViewModel = viewModel(factory = AskViewModel.factory(AppGraph.api))
                    AskRoute(viewModel = askViewModel, modifier = Modifier.padding(innerPadding))
                }
            }
        }
    }
}
