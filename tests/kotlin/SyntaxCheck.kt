import com.intellij.openapi.util.Disposer
import com.intellij.psi.PsiErrorElement
import com.intellij.psi.util.PsiTreeUtil
import org.jetbrains.kotlin.cli.jvm.compiler.EnvironmentConfigFiles
import org.jetbrains.kotlin.cli.jvm.compiler.KotlinCoreEnvironment
import org.jetbrains.kotlin.config.CompilerConfiguration
import org.jetbrains.kotlin.psi.KtPsiFactory
import java.io.File

/** Parser check only. It deliberately does not stub Android/Compose dependencies. */
fun main(args: Array<String>) {
    val disposable = Disposer.newDisposable()
    try {
        val environment = KotlinCoreEnvironment.createForProduction(disposable, CompilerConfiguration(), EnvironmentConfigFiles.JVM_CONFIG_FILES)
        val factory = KtPsiFactory(environment.project, false)
        val files = File(args[0]).walkTopDown().onEnter { it.name !in setOf(".gradle", ".kotlin", "build", "venv") }
            .filter { it.isFile && (it.extension == "kt" || it.extension == "kts") }.toList()
        var errors = 0
        for (file in files) {
            val parsed = factory.createFile(file.name, file.readText())
            for (error in PsiTreeUtil.collectElementsOfType(parsed, PsiErrorElement::class.java)) {
                System.err.println("${file.path}:${error.textRange}: ${error.errorDescription}")
                errors++
            }
        }
        check(errors == 0) { "$errors Kotlin syntax errors" }
        println("Kotlin syntax: ${files.size} files parsed; Android/Compose type checking not performed")
    } finally { Disposer.dispose(disposable) }
}
