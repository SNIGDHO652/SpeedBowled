package dev.speedbowled.speedbowled

import android.app.Activity
import android.content.Intent
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.File

// Use SAF so a large gallery movie never has to fit into one method-channel message.
class MainActivity : FlutterActivity() {
    private var pending: MethodChannel.Result? = null
    private var backup: String? = null
    private var sourcePath: String? = null
    private var limit = 0L
    override fun configureFlutterEngine(engine: FlutterEngine) {
        super.configureFlutterEngine(engine)
        MethodChannel(engine.dartExecutor.binaryMessenger, "dev.speedbowled/files")
            .setMethodCallHandler { call, reply ->
                if (pending != null) {
                    reply.error("busy", "Another file dialog is open.", null)
                    return@setMethodCallHandler
                }
                val save = call.method == "save"
                backup = if (save) call.argument<String>("data") else null
                sourcePath = if (save) call.argument<String>("source") else null
                limit = call.argument<Number>("limit")?.toLong() ?: 1048576L
                val intent = Intent(if (save) Intent.ACTION_CREATE_DOCUMENT else Intent.ACTION_OPEN_DOCUMENT)
                intent.type = if (save) call.argument<String>("mime") ?: "application/json" else call.argument<String>("type") ?: "*/*"
                intent.addCategory(Intent.CATEGORY_OPENABLE)
                if (save) intent.putExtra(Intent.EXTRA_TITLE, call.argument<String>("name") ?: "SpeedBowled-cameras.json")
                pending = reply
                try { startActivityForResult(intent, 7091) }
                catch (e: Exception) { pending = null; backup = null; sourcePath = null; reply.error("open", e.message, null) }
            }
    }
    @Deprecated("Activity result compatibility")
    override fun onActivityResult(code: Int, result: Int, data: Intent?) {
        if (code != 7091) { super.onActivityResult(code, result, data); return }
        val reply = pending ?: return
        val uri = data?.data
        val text = backup
        val source = sourcePath
        val maxBytes = limit
        pending = null
        backup = null
        sourcePath = null
        if (result != Activity.RESULT_OK || uri == null) { reply.success(null); return }
        Thread {
            var copied: File? = null
            try {
                if (text != null) {
                    requireNotNull(contentResolver.openOutputStream(uri, "wt")).use { it.write(text.toByteArray()) }
                    runOnUiThread { reply.success(true) }
                } else if (source != null) {
                    File(source).inputStream().use { input ->
                        requireNotNull(contentResolver.openOutputStream(uri, "wt")).use { output ->
                            input.copyTo(output)
                        }
                    }
                    runOnUiThread { reply.success(true) }
                } else {
                    val file = File.createTempFile("sb-input-", ".bin", cacheDir)
                    copied = file
                    requireNotNull(contentResolver.openInputStream(uri)).use { input ->
                        file.outputStream().use { output ->
                            val buffer = ByteArray(65536)
                            var size = 0L
                            while (true) {
                                val n = input.read(buffer)
                                if (n < 0) break
                                size += n
                                require(size <= maxBytes) { "This file exceeds the size limit." }
                                output.write(buffer, 0, n)
                            }
                        }
                    }
                    runOnUiThread { reply.success(file.absolutePath) }
                }
            } catch (e: Exception) {
                copied?.delete()
                runOnUiThread { reply.error("file", e.message, null) }
            }
        }.start()
    }
}
