# github-implementation-radar

Ein manuell startbarer Mistral-Workflow, der über den GitHub-Konnektor `github_app` wichtige und interessante Implementierungen sucht. Er prüft README, Projektstruktur, ausgewählte Implementierungsdateien, Commits und Releases und gibt einen begründeten Report als `ChatAssistantWorkflowOutput` zurück. Der Workflow ist vollständig lesend und erstellt keine Issues, Kommentare, Branches oder Dateiänderungen.

## Suchprofile

| Profil | Sprachen | Mindest-Stars | Aktivitätsfenster |
| --- | --- | ---: | ---: |
| AI Engineering & Agents | Python, TypeScript | 500 | 6 Monate |
| Developer Tools & Code Quality | TypeScript, Python, Go, Rust | 500 | 6 Monate |
| Data, Cloud & Infrastructure | Go, Rust, Python, Java | 1.000 | 12 Monate |

Pro Profil werden höchstens 12 Kandidaten zusammengeführt und höchstens 6 näher untersucht. Das Ergebnis enthält höchstens 5 Treffer pro Profil; profilübergreifende Duplikate werden nur einmal ausgegeben. Die Gewichtung ist Relevanz 35 %, Umsetzungsqualität 30 %, Pflege/Aktivität 20 % und Community 15 %.

Die Recherche ist wegen GitHub-Suchlimits und dieser festen Grenzen nicht vollständig. Modellbewertungen werden nur mit URLs akzeptiert, die in den zuvor geladenen GitHub-Belegen vorhanden sind.

## Lokal starten

Voraussetzungen: Git, Python 3.12–3.14, uv, Bun und die Mistral CLI. Der API Key muss zum gleichen Mistral-Benutzer und Workspace gehören wie das vorhandene GitHub-Credential und Workflows-Zugriff haben.

1. Dependencies installieren:

   ```bash
   bun run install-all
   ```

2. Eine lokale `.env` im Repository-Root erstellen und den Key nur lokal eintragen:

   ```dotenv
   MISTRAL_API_KEY=hier_lokal_eintragen
   DEPLOYMENT_NAME=github-implementation-radar-local
   ```

   `.env` ist gitignored. Niemals einen echten Key committen oder im Chat teilen.

3. Den Worker starten:

   ```bash
   mistral apps dev --filter worker --json
   ```

   Die erste lokale OBO-Registrierung unter dem neuen Deployment-Namen härtet das Deployment automatisch und pinnt den aktuellen Benutzer.

4. In Studio den Workflow `github-implementation-radar` manuell starten. Für alle Profile reicht als Input:

   ```json
   {}
   ```

   Für einen kleineren Testlauf beispielsweise:

   ```json
   {
     "profiles": ["ai-engineering"]
   }
   ```

   Mögliche Werte sind `ai-engineering`, `developer-tools` und `data-cloud-infrastructure`. Der Worker muss während der Ausführung weiterlaufen. Modellaufrufe verbrauchen das API-Budget des startenden Benutzerkontexts.

## Checks

```bash
bunx nx run worker:typecheck
bunx nx run worker:test
bunx nx run worker:semgrep
bun run check
```

Die Tests verwenden synthetische GitHub-Antworten und gemockte Activities. Der End-to-End-Test führt den Workflow mit einem In-Memory-Worker aus; für einen echten Connector- und Modelllauf ist der oben beschriebene lokale Start nötig.

## Implementierung

- `apps/worker/src/worker/workflows/github_implementation_radar.py`: Profile, Connector-Aktivitäten, Belegprüfung, Ranking und Report.
- `apps/worker/tests/test_github_implementation_radar.py`: Filter-, Parser-, Ranking-, Fallen- und End-to-End-Tests.
- `AGENTS.md` und `.agents/skills/capability-workflows/`: verbindliche Regeln des generierten Mistral-Workflow-Scaffolds.
