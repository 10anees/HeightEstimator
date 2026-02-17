package com.example.heightestimator

import com.example.heightestimator.ui.theme.HeightEstimatorTheme
import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.mlkit.vision.MlKitAnalyzer
import androidx.camera.view.CameraController.COORDINATE_SYSTEM_VIEW_REFERENCED
import androidx.camera.view.LifecycleCameraController
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.FlipCameraAndroid
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Visibility
import androidx.compose.material.icons.filled.VisibilityOff
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.pose.Pose
import com.google.mlkit.vision.pose.PoseDetection
import com.google.mlkit.vision.pose.PoseLandmark
import com.google.mlkit.vision.pose.accurate.AccuratePoseDetectorOptions
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            HeightEstimatorTheme {
                MLKitHeightApp()
            }
        }
    }
}

enum class AppState { CALIBRATION_MARK, CALIBRATION_INPUT, MEASUREMENT }

@Composable
fun MLKitHeightApp() {
    val context = LocalContext.current
    var hasPermission by remember { mutableStateOf(false) }

    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        hasPermission = it
    }

    LaunchedEffect(Unit) {
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            hasPermission = true
        } else {
            launcher.launch(Manifest.permission.CAMERA)
        }
    }

    if (hasPermission) {
        PoseCameraScreen()
    } else {
        Surface(
            modifier = Modifier.fillMaxSize(),
            color = MaterialTheme.colorScheme.background
        ) {
            Box(
                modifier = Modifier.fillMaxSize(),
                contentAlignment = Alignment.Center
            ) {
                Card(
                    modifier = Modifier.padding(24.dp),
                    shape = RoundedCornerShape(16.dp),
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.surface
                    ),
                    elevation = CardDefaults.cardElevation(defaultElevation = 8.dp)
                ) {
                    Column(
                        modifier = Modifier.padding(32.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(20.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Filled.FlipCameraAndroid,
                            contentDescription = "Camera",
                            modifier = Modifier.size(64.dp),
                            tint = MaterialTheme.colorScheme.primary
                        )
                        Text(
                            "Camera Permission Required",
                            style = MaterialTheme.typography.headlineMedium,
                            color = MaterialTheme.colorScheme.onSurface
                        )
                        Text(
                            "This app uses your camera to detect poses and estimate height accurately. Camera access is required for the app to function.",
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            textAlign = androidx.compose.ui.text.style.TextAlign.Center
                        )
                        Button(
                            onClick = { launcher.launch(Manifest.permission.CAMERA) },
                            modifier = Modifier.fillMaxWidth(),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = MaterialTheme.colorScheme.primary
                            )
                        ) {
                            Text(
                                "Grant Camera Permission",
                                style = MaterialTheme.typography.labelLarge,
                                modifier = Modifier.padding(8.dp)
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun PoseCameraScreen() {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val executor: ExecutorService = remember { Executors.newSingleThreadExecutor() }

    // ── State ──
    var appState by remember { mutableStateOf(AppState.CALIBRATION_MARK) }
    var refPoints by remember { mutableStateOf(listOf<Offset>()) }
    var inputHeight by remember { mutableStateOf("") }
    var pixelsPerCm by remember { mutableFloatStateOf(0f) }
    var isBackCamera by remember { mutableStateOf(true) }
    var showCalibrationUI by remember { mutableStateOf(true) }

    // Live Pose Data
    var detectedPose by remember { mutableStateOf<Pose?>(null) }
    
    // ── COORDINATE TRANSFORMATION STATE ──
    var previewWidth by remember { mutableIntStateOf(0) }
    var previewHeight by remember { mutableIntStateOf(0) }
    var sensorWidth by remember { mutableIntStateOf(0) }
    var sensorHeight by remember { mutableIntStateOf(0) }
    var sensorRotation by remember { mutableIntStateOf(0) }

    // ── Setup Pose Detector ──
    val poseDetector = remember {
        val options = AccuratePoseDetectorOptions.Builder()
            .setDetectorMode(AccuratePoseDetectorOptions.STREAM_MODE)
            .setPreferredHardwareConfigs(AccuratePoseDetectorOptions.CPU_GPU)
            .build()
        PoseDetection.getClient(options)
    }

    // ── Camera Controller ──
    val cameraController = remember {
        LifecycleCameraController(context).apply {
            setEnabledUseCases(
                LifecycleCameraController.IMAGE_ANALYSIS or
                LifecycleCameraController.IMAGE_CAPTURE
            )
            cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA
        }
    }

    LaunchedEffect(isBackCamera) {
        cameraController.cameraSelector = if (isBackCamera) {
            CameraSelector.DEFAULT_BACK_CAMERA
        } else {
            CameraSelector.DEFAULT_FRONT_CAMERA
        }
    }

    // ── TRANSFORM LOGIC ──
    fun transformPoint(x: Float, y: Float): Offset {
        if (sensorWidth == 0 || sensorHeight == 0 || previewWidth == 0 || previewHeight == 0) {
            return Offset(x, y)
        }

        // 1. SWAP DIMENSIONS IF ROTATED
        // If camera is rotated 90 or 270 (Portrait), the "Logic Width" is actually the Sensor Height.
        val isPortrait = sensorRotation == 90 || sensorRotation == 270
        val effectiveWidth = if (isPortrait) sensorHeight.toFloat() else sensorWidth.toFloat()
        val effectiveHeight = if (isPortrait) sensorWidth.toFloat() else sensorHeight.toFloat()

        // 2. Calculate Scale (Center Crop / Aspect Fill)
        val widthRatio = previewWidth.toFloat() / effectiveWidth
        val heightRatio = previewHeight.toFloat() / effectiveHeight
        val scaleFactor = maxOf(widthRatio, heightRatio) 

        // 3. Scale the point
        val scaledX = x * scaleFactor
        val scaledY = y * scaleFactor

        // 4. Center the result
        val scaledImageWidth = effectiveWidth * scaleFactor
        val scaledImageHeight = effectiveHeight * scaleFactor
        val offsetX = (scaledImageWidth - previewWidth) / 2f
        val offsetY = (scaledImageHeight - previewHeight) / 2f

        return Offset(scaledX - offsetX, scaledY - offsetY)
    }

    // ── Height Calculation ──
    fun getImprovedPersonHeightPx(pose: Pose): Float? {
        val leftEye = pose.getPoseLandmark(PoseLandmark.LEFT_EYE)
        val rightEye = pose.getPoseLandmark(PoseLandmark.RIGHT_EYE)
        val nose = pose.getPoseLandmark(PoseLandmark.NOSE)
        val leftHeel = pose.getPoseLandmark(PoseLandmark.LEFT_HEEL)
        val rightHeel = pose.getPoseLandmark(PoseLandmark.RIGHT_HEEL)

        if (leftEye == null || rightEye == null || nose == null || leftHeel == null || rightHeel == null) return null

        // TRANSFORM ALL POINTS FIRST
        val lHeel = transformPoint(leftHeel.position.x, leftHeel.position.y)
        val rHeel = transformPoint(rightHeel.position.x, rightHeel.position.y)
        val lEye = transformPoint(leftEye.position.x, leftEye.position.y)
        val rEye = transformPoint(rightEye.position.x, rightEye.position.y)
        val n = transformPoint(nose.position.x, nose.position.y)

        // 1. Bottom: Avg Heels + SHOE BUFFER
        val avgHeelY = (lHeel.y + rHeel.y) / 2f
        // Using the nose-to-eye distance as a "unit" of scale
        val faceUnit = abs(n.y - ((lEye.y + rEye.y) / 2f))
        
        // Add 0.5 units downwards to account for shoe sole / ground contact
        val estimatedBottomY = avgHeelY + (faceUnit * 0.5f)

        // 2. Top: AGGRESSIVE EXTRAPOLATION
        // 3.8 to cover forehead + skull + hair.
        val avgEyeY = (lEye.y + rEye.y) / 2f
        val estimatedTopY = avgEyeY - (faceUnit * 3.8f)

        return abs(estimatedBottomY - estimatedTopY)
    }

    Box(modifier = Modifier.fillMaxSize()) {

        // 1. Camera Preview
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                PreviewView(ctx).apply {
                    this.controller = cameraController
                    cameraController.bindToLifecycle(lifecycleOwner)
                    implementationMode = PreviewView.ImplementationMode.COMPATIBLE 

                    post {
                        previewWidth = width
                        previewHeight = height
                    }

                    cameraController.setImageAnalysisAnalyzer(
                        ContextCompat.getMainExecutor(ctx),
                        { imageProxy ->
                            // Update Sensor Dims & Rotation dynamically
                            val rotation = imageProxy.imageInfo.rotationDegrees
                            if (sensorWidth != imageProxy.width || sensorRotation != rotation) {
                                sensorWidth = imageProxy.width
                                sensorHeight = imageProxy.height
                                sensorRotation = rotation
                            }
                            
                            val mlKitAnalyzer = MlKitAnalyzer(
                                listOf(poseDetector),
                                ImageAnalysis.COORDINATE_SYSTEM_ORIGINAL,
                                ContextCompat.getMainExecutor(ctx)
                            ) { result: MlKitAnalyzer.Result? ->
                                val poseResult = result?.getValue(poseDetector)
                                if (poseResult != null && poseResult.allPoseLandmarks.isNotEmpty()) {
                                    detectedPose = poseResult
                                } else {
                                    detectedPose = null
                                }
                            }
                            mlKitAnalyzer.analyze(imageProxy)
                        }
                    )
                }
            }
        )

        // 2. Overlay
        Box(
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(appState) {
                    detectTapGestures { offset ->
                        if (appState == AppState.CALIBRATION_MARK) {
                            if (refPoints.size < 2) refPoints = refPoints + offset
                            if (refPoints.size == 2) appState = AppState.CALIBRATION_INPUT
                        }
                    }
                }
        ) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                // A. Calibration Lines
                if (refPoints.isNotEmpty()) {
                    refPoints.forEach { 
                        drawCircle(Color(0xFF00BFA5), 24f, it)
                        drawCircle(Color.White, 20f, it)
                    }
                    if (refPoints.size == 2) {
                        drawLine(Color(0xFF00BFA5), refPoints[0], refPoints[1], strokeWidth = 10f)
                    }
                }

                // B. Skeleton
                if (detectedPose != null) {
                    val p = detectedPose!!
                    
                    // Draw Skeleton Connections
                    fun connect(l1: Int, l2: Int) {
                        val p1 = p.getPoseLandmark(l1)
                        val p2 = p.getPoseLandmark(l2)
                        if (p1 != null && p2 != null) {
                            // Apply Transform here!
                            val t1 = transformPoint(p1.position.x, p1.position.y)
                            val t2 = transformPoint(p2.position.x, p2.position.y)
                            drawLine(Color(0xFF00BFA5).copy(alpha=0.7f), t1, t2, strokeWidth = 6f)
                        }
                    }
                    connect(PoseLandmark.LEFT_SHOULDER, PoseLandmark.RIGHT_SHOULDER)
                    connect(PoseLandmark.LEFT_SHOULDER, PoseLandmark.LEFT_HIP)
                    connect(PoseLandmark.RIGHT_SHOULDER, PoseLandmark.RIGHT_HIP)
                    connect(PoseLandmark.LEFT_HIP, PoseLandmark.LEFT_KNEE)
                    connect(PoseLandmark.RIGHT_HIP, PoseLandmark.RIGHT_KNEE)
                    connect(PoseLandmark.LEFT_KNEE, PoseLandmark.LEFT_HEEL)
                    connect(PoseLandmark.RIGHT_KNEE, PoseLandmark.RIGHT_HEEL)

                    // Draw Landmarks
                    p.allPoseLandmarks.forEach { lm ->
                        val t = transformPoint(lm.position.x, lm.position.y)
                        drawCircle(Color(0xFF00BFA5), 12f, t)
                    }

                    // C. Measurement Line
                    if (appState == AppState.MEASUREMENT) {
                        val hPx = getImprovedPersonHeightPx(p)
                        if (hPx != null) {
                            val leftEye = p.getPoseLandmark(PoseLandmark.LEFT_EYE)!!
                            val leftHeel = p.getPoseLandmark(PoseLandmark.LEFT_HEEL)!!
                            
                            val tEye = transformPoint(leftEye.position.x, leftEye.position.y)
                            val tHeel = transformPoint(leftHeel.position.x, leftHeel.position.y)
                            
                            // Draw Ruler
                            val x = tEye.x - 80f
                            drawLine(Color.Yellow, Offset(x, tEye.y), Offset(x, tHeel.y), 12f)
                            drawLine(Color.Red, Offset(x-30, tEye.y), Offset(x+30, tEye.y), 8f)
                            drawLine(Color.Red, Offset(x-30, tHeel.y), Offset(x+30, tHeel.y), 8f)
                        }
                    }
                }
            }
        }
        // 3. Camera Controls
        Row(
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(16.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            // Recalibrate/Back button during calibration
            if (appState == AppState.CALIBRATION_MARK && refPoints.isNotEmpty()) {
                FloatingActionButton(
                    onClick = {
                        refPoints = emptyList()
                        pixelsPerCm = 0f
                    },
                    containerColor = MaterialTheme.colorScheme.secondary
                ) {
                    Icon(
                        imageVector = Icons.Filled.Refresh,
                        contentDescription = "Recalibrate"
                    )
                }
            }
            
            // Toggle UI Visibility Button
            FloatingActionButton(
                onClick = { showCalibrationUI = !showCalibrationUI },
                containerColor = MaterialTheme.colorScheme.secondaryContainer
            ) {
                Icon(
                    imageVector = if (showCalibrationUI) Icons.Filled.VisibilityOff else Icons.Filled.Visibility,
                    contentDescription = if (showCalibrationUI) "Hide Instructions" else "Show Instructions",
                    tint = MaterialTheme.colorScheme.onSecondaryContainer
                )
            }
            
            // Camera Flip Button
            FloatingActionButton(
                onClick = { isBackCamera = !isBackCamera },
                containerColor = MaterialTheme.colorScheme.primary
            ) {
                Icon(
                    imageVector = Icons.Filled.FlipCameraAndroid,
                    contentDescription = "Flip Camera"
                )
            }
        }

        // 3. UI Layer
        if (showCalibrationUI) {
            Column(
                modifier = Modifier.align(Alignment.BottomCenter).padding(24.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                // Debug info to verify rotation fix
                Text(
                    "Debug: Cam ${sensorWidth}x${sensorHeight} Rot:$sensorRotation", 
                    color = Color.Gray, fontSize = 10.sp
                )
                
                

                Card(
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.surface.copy(alpha = 0.9f)
                    ),
                    shape = RoundedCornerShape(16.dp),
                    elevation = CardDefaults.cardElevation(defaultElevation = 8.dp)
                ) {
                    Column(
                        Modifier.padding(20.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        when(appState) {
                            AppState.CALIBRATION_MARK -> {
                                Text(
                                    "Calibration Setup",
                                    style = MaterialTheme.typography.titleLarge,
                                    color = MaterialTheme.colorScheme.primary
                                )
                                Divider(modifier = Modifier.padding(vertical = 8.dp))
                                Text(
                                    "Place reference object at foot level",
                                    style = MaterialTheme.typography.bodyLarge,
                                    color = MaterialTheme.colorScheme.onSurface
                                )
                                Text(
                                    "Tap TOP and BOTTOM of object",
                                    style = MaterialTheme.typography.bodyLarge,
                                    color = MaterialTheme.colorScheme.onSurface
                                )
                                if (refPoints.isNotEmpty()) {
                                    Text(
                                        "✓ Point ${refPoints.size}/2 marked",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.tertiary
                                    )
                                }
                            }
                            AppState.CALIBRATION_INPUT -> {
                                Text(
                                    "Enter Reference Height",
                                    style = MaterialTheme.typography.titleLarge,
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }
                            AppState.MEASUREMENT -> {
                                if (detectedPose == null) {
                                    Text(
                                        "⚠️ No person detected",
                                        style = MaterialTheme.typography.titleMedium,
                                        color = MaterialTheme.colorScheme.error
                                    )
                                    Text(
                                        "Stand in front of camera",
                                        style = MaterialTheme.typography.bodyMedium,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant
                                    )
                                } else {
                                    // Calculate CM
                                    val pxH = getImprovedPersonHeightPx(detectedPose!!) ?: 0f
                                    if (pixelsPerCm > 0) {
                                        val cm = pxH / pixelsPerCm
                                        Text(
                                            "Height Estimation",
                                            style = MaterialTheme.typography.titleMedium,
                                            color = MaterialTheme.colorScheme.onSurface
                                        )
                                        Text(
                                            "%.1f cm".format(cm),
                                            style = MaterialTheme.typography.displayLarge,
                                            color = MaterialTheme.colorScheme.primary
                                        )
                                        Text(
                                            "(%.2f ft)".format(cm / 30.48),
                                            style = MaterialTheme.typography.bodyLarge,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
                
                Spacer(Modifier.height(16.dp))

                if (appState == AppState.CALIBRATION_INPUT) {
                    Card(
                        colors = CardDefaults.cardColors(
                            containerColor = MaterialTheme.colorScheme.primaryContainer
                        ),
                        shape = RoundedCornerShape(12.dp)
                    ) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            OutlinedTextField(
                                value = inputHeight,
                                onValueChange = { inputHeight = it },
                                label = { Text("Height in cm") },
                                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                                modifier = Modifier.width(160.dp),
                                colors = OutlinedTextFieldDefaults.colors(
                                    focusedBorderColor = MaterialTheme.colorScheme.primary,
                                    focusedLabelColor = MaterialTheme.colorScheme.primary
                                )
                            )
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                OutlinedButton(
                                    onClick = {
                                        appState = AppState.CALIBRATION_MARK
                                        refPoints = emptyList()
                                        inputHeight = ""
                                    }
                                ) {
                                    Text("Back")
                                }
                                Button(
                                    onClick = {
                                        val h = inputHeight.toFloatOrNull()
                                        if (h != null && h > 0 && refPoints.size == 2) {
                                            val distPx = sqrt(
                                                (refPoints[0].x - refPoints[1].x).let { it*it } + 
                                                (refPoints[0].y - refPoints[1].y).let { it*it }
                                            )
                                            pixelsPerCm = distPx / h
                                            appState = AppState.MEASUREMENT
                                        }
                                    },
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = MaterialTheme.colorScheme.primary
                                    )
                                ) {
                                    Text("Confirm")
                                }
                            }
                        }
                    }
                }
                
                if (appState == AppState.MEASUREMENT) {
                    Button(
                        onClick = {
                            appState = AppState.CALIBRATION_MARK
                            refPoints = emptyList()
                            pixelsPerCm = 0f
                        },
                        colors = ButtonDefaults.buttonColors(
                            containerColor = MaterialTheme.colorScheme.secondary
                        )
                    ) {
                        Icon(
                            imageVector = Icons.Filled.Refresh,
                            contentDescription = null,
                            modifier = Modifier.size(20.dp)
                        )
                        Spacer(Modifier.width(8.dp))
                        Text("Recalibrate")
                    }
                }
            }
        }
    }
}