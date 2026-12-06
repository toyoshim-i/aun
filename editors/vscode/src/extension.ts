import * as vscode from "vscode";
import {
  LanguageClient,
  LanguageClientOptions,
  ServerOptions,
} from "vscode-languageclient/node";

let client: LanguageClient | undefined;

const RULE_DOC_SCHEME = "aun-doc";

class AunDocContentProvider implements vscode.TextDocumentContentProvider {
  private readonly docs = new Map<string, string>();
  private readonly emitter = new vscode.EventEmitter<vscode.Uri>();
  readonly onDidChange = this.emitter.event;

  setContent(code: string, markdown: string): vscode.Uri {
    const uri = vscode.Uri.parse(`${RULE_DOC_SCHEME}:/${encodeURIComponent(code)}.md`);
    this.docs.set(uri.toString(), markdown);
    this.emitter.fire(uri);
    return uri;
  }

  provideTextDocumentContent(uri: vscode.Uri): string {
    return this.docs.get(uri.toString()) ?? "# Aun Guide\n\nNo content available.";
  }
}

function createClient(): LanguageClient {
  const config = vscode.workspace.getConfiguration("aun");
  const serverPath = config.get<string>("server.path", "aun");
  const extraArgs = config.get<string[]>("server.extraArgs", []);

  const serverOptions: ServerOptions = {
    command: serverPath,
    args: ["lsp", ...extraArgs],
  };

  const clientOptions: LanguageClientOptions = {
    documentSelector: [{ scheme: "file", language: "aun" }],
    synchronize: {
      fileEvents: vscode.workspace.createFileSystemWatcher("**/{*.aun,aun.toml}"),
    },
  };

  return new LanguageClient(
    "aun-lsp",
    "Aun Language Server",
    serverOptions,
    clientOptions
  );
}

export async function activate(context: vscode.ExtensionContext): Promise<void> {
  const docProvider = new AunDocContentProvider();
  context.subscriptions.push(
    vscode.workspace.registerTextDocumentContentProvider(RULE_DOC_SCHEME, docProvider)
  );

  context.subscriptions.push(
    vscode.commands.registerCommand(
      "aun.showRule",
      async (code?: string, _title?: string, markdown?: string) => {
        if (!code || !markdown) {
          vscode.window.showInformationMessage(
            "Invoke this command from an Aun diagnostic quick fix to view its rule guide."
          );
          return;
        }
        const uri = docProvider.setContent(code, markdown);
        await vscode.commands.executeCommand("markdown.showPreviewToSide", uri);
      }
    )
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("aun.restartServer", async () => {
      if (client) {
        await client.stop();
        client = undefined;
      }
      client = createClient();
      await client.start();
      vscode.window.showInformationMessage("Aun Language Server restarted.");
    })
  );

  let terminal: vscode.Terminal | undefined;
  const runInAunTerminal = (cmdLine: string): void => {
    if (!terminal || terminal.exitStatus !== undefined) {
      terminal = vscode.window.createTerminal("Aun");
    }
    terminal.show(true);
    terminal.sendText(cmdLine);
  };

  context.subscriptions.push(
    vscode.commands.registerCommand("aun.runTest", async (targetPath?: string) => {
      const file = targetPath ?? vscode.window.activeTextEditor?.document.uri.fsPath;
      if (!file) {
        vscode.window.showWarningMessage("No Aun file selected for `aun test`.");
        return;
      }
      const serverPath = vscode.workspace
        .getConfiguration("aun")
        .get<string>("server.path", "aun");
      runInAunTerminal(`${quoteShell(serverPath)} test ${quoteShell(file)}`);
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("aun.runInspect", async (targetPath?: string) => {
      const file = targetPath ?? vscode.window.activeTextEditor?.document.uri.fsPath;
      if (!file) {
        vscode.window.showWarningMessage("No Aun file selected for `aun inspect`.");
        return;
      }
      const serverPath = vscode.workspace
        .getConfiguration("aun")
        .get<string>("server.path", "aun");
      runInAunTerminal(`${quoteShell(serverPath)} inspect ${quoteShell(file)}`);
    })
  );

  client = createClient();
  await client.start();
}

function quoteShell(arg: string): string {
  return `'${arg.replace(/'/g, "'\\''")}'`;
}

export async function deactivate(): Promise<void> {
  if (client) {
    await client.stop();
    client = undefined;
  }
}
