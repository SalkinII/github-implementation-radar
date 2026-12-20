import asyncio
import json
from datetime import datetime, timedelta, timezone
from typing import Any

import mistralai.workflows as workflows
import pytest
from mistralai.workflows.testing import create_test_worker
from worker.workflows import github_implementation_radar as radar


def make_repository(full_name: str = "acme/radar", **overrides: Any) -> radar.Repository:
    values: dict[str, Any] = {
        "full_name": full_name,
        "html_url": f"https://github.com/{full_name}",
        "description": "A useful implementation",
        "language": "Python",
        "stars": 1_000,
        "forks": 100,
        "pushed_at": "2026-12-01T00:00:00Z",
        "updated_at": "2026-12-01T00:00:00Z",
    }
    values.update(overrides)
    return radar.Repository(**values)


def make_assessment(full_name: str = "acme/radar", **overrides: Any) -> radar.CandidateAssessment:
    values: dict[str, Any] = {
        "full_name": full_name,
        "relevance": 0.8,
        "implementation_quality": 0.6,
        "maintenance": 0.4,
        "summary": "Belegte Umsetzung",
        "strengths": ["Klare Struktur"],
        "caveats": [],
        "evidence_urls": [f"https://github.com/{full_name}"],
    }
    values.update(overrides)
    return radar.CandidateAssessment(**values)


def make_evidence(repository: radar.Repository) -> radar.RepositoryEvidence:
    readme_url = f"{repository.html_url}/README.md"
    return radar.RepositoryEvidence(
        repository=repository,
        readme_path="README.md",
        readme_url=readme_url,
        readme="Readme",
        structure=[],
        files=[],
        commits=[],
        releases=[],
        evidence_urls=[repository.html_url, readme_url],
    )


def repository_payload(full_name: str, **overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "full_name": full_name,
        "html_url": f"https://github.com/{full_name}",
        "description": "Description",
        "language": "Python",
        "stargazers_count": 1_000,
        "forks_count": 100,
        "pushed_at": "2026-12-01T00:00:00Z",
        "updated_at": "2026-12-01T00:00:00Z",
        "archived": False,
        "fork": False,
    }
    values.update(overrides)
    return values


def envelope(payload: Any) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": json.dumps({"result": payload})}]}


def test_parse_connector_result_unwraps_mcp_and_result() -> None:
    raw = envelope({"items": [1, 2]})
    assert radar.parse_connector_result(raw) == {"items": [1, 2]}


def test_extract_file_text_reads_text_and_resource_entries() -> None:
    raw = {
        "result": {
            "content": [
                {"type": "text", "text": "hello "},
                {"type": "resource", "resource": {"text": "world"}},
            ]
        }
    }
    assert radar.extract_file_text(raw) == "hello world"


def test_extract_file_text_preserves_json_file_content() -> None:
    raw = envelope({"content": [{"type": "text", "text": '{"ok":true}'}]})
    assert radar.extract_file_text(raw) == '{"ok":true}'


def test_repository_from_payload_maps_metrics_and_license() -> None:
    payload = repository_payload("acme/radar", license={"spdx_id": "MIT"})
    repository = radar.repository_from_payload(payload)
    assert repository.owner == "acme"
    assert repository.repo == "radar"
    assert repository.stars == 1_000
    assert repository.license == "MIT"


@pytest.mark.parametrize("full_name", ["acme", "acme/repo/extra", "bad name/repo", "acme/bad?"])
def test_repository_rejects_invalid_full_name(full_name: str) -> None:
    with pytest.raises(ValueError):
        radar.repository_from_payload(repository_payload(full_name))


def test_repository_rejects_external_url() -> None:
    payload = repository_payload("acme/radar", html_url="https://example.com/acme/radar")
    with pytest.raises(ValueError):
        radar.repository_from_payload(payload)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, True),
        ({"archived": True}, False),
        ({"fork": True}, False),
        ({"stars": 499}, False),
        ({"language": "Go"}, False),
        ({"pushed_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z"}, False),
        ({"pushed_at": None, "updated_at": "2026-12-01T00:00:00Z"}, True),
        ({"pushed_at": None, "updated_at": None}, True),
    ],
)
def test_matches_profile(overrides: dict[str, Any], expected: bool) -> None:
    repository = make_repository(**overrides)
    assert radar.matches_profile(repository, radar.PROFILES[0], "2026-06-20") is expected


class SearchClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append({"tool_name": tool_name, "arguments": arguments})
        query = arguments["query"]
        language = "python" if "language:python" in query else "typescript"
        items = [
            repository_payload(
                f"acme/{language}-{index}",
                language=language.title(),
                stargazers_count=2_000 - index,
            )
            for index in range(7)
        ]
        return envelope({"items": items})


async def test_search_activity_deduplicates_filters_and_caps_results() -> None:
    client = SearchClient()
    result = await radar.search_github_profile_with_client(radar.PROFILES[0], "2026-06-20", client)
    assert len(result) == radar.MAX_CANDIDATES
    assert len({repository.full_name for repository in result}) == radar.MAX_CANDIDATES
    assert len(client.calls) == 2
    assert all("stars:>=500" in call["arguments"]["query"] for call in client.calls)
    assert all("pushed:>=2026-06-20" in call["arguments"]["query"] for call in client.calls)


def test_select_file_entries_skips_tests_and_nonImplementation_files() -> None:
    entries = [
        radar.RepositoryEntry(name="main.py", path="main.py", kind="file"),
        radar.RepositoryEntry(name="component.tsx", path="src/component.tsx", kind="file"),
        radar.RepositoryEntry(name="test_main.py", path="tests/test_main.py", kind="file"),
        radar.RepositoryEntry(name="types.d.ts", path="src/types.d.ts", kind="file"),
        radar.RepositoryEntry(name=".hidden.py", path=".hidden.py", kind="file"),
        radar.RepositoryEntry(name="README.md", path="README.md", kind="file"),
    ]
    selected = radar.select_file_entries(entries, ["python", "typescript"])
    assert [entry.path for entry in selected] == ["main.py", "src/component.tsx"]


def test_select_source_directories_uses_priority() -> None:
    entries = [
        radar.RepositoryEntry(name="packages", path="packages", kind="dir"),
        radar.RepositoryEntry(name="src", path="src", kind="dir"),
        radar.RepositoryEntry(name="docs", path="docs", kind="dir"),
    ]
    selected = radar.select_source_directories(entries)
    assert [entry.path for entry in selected] == ["src", "packages"]


def test_community_score_stays_within_bounds() -> None:
    assert radar.community_score(make_repository(stars=0, forks=0)) == 0
    assert radar.community_score(make_repository(stars=10**9, forks=10**9)) == 1


def test_score_assessments_uses_fixed_weights() -> None:
    repository = make_repository()
    evidence = make_evidence(repository)
    assessment = make_assessment()
    scored, warnings = radar.score_assessments(
        radar.ProfileId.AI_ENGINEERING,
        [evidence],
        radar.ProfileAssessments(assessments=[assessment]),
    )
    expected_community = radar.community_score(repository)
    expected_total = 0.35 * 0.8 + 0.30 * 0.6 + 0.20 * 0.4 + 0.15 * expected_community
    assert warnings == []
    assert len(scored) == 1
    assert scored[0].total_score == pytest.approx(expected_total)


def test_score_assessments_rejects_unknown_repository() -> None:
    evidence = make_evidence(make_repository())
    assessment = make_assessment("acme/unknown", evidence_urls=["https://github.com/acme/unknown"])
    scored, warnings = radar.score_assessments(
        radar.ProfileId.AI_ENGINEERING,
        [evidence],
        radar.ProfileAssessments(assessments=[assessment]),
    )
    assert scored == []
    assert "unbekanntes Repository" in warnings[0]


def test_score_assessments_rejects_invented_evidence() -> None:
    evidence = make_evidence(make_repository())
    assessment = make_assessment(evidence_urls=["https://example.com/invented"])
    scored, warnings = radar.score_assessments(
        radar.ProfileId.AI_ENGINEERING,
        [evidence],
        radar.ProfileAssessments(assessments=[assessment]),
    )
    assert scored == []
    assert "ungültigen Belegen" in warnings[0]


def test_score_assessments_rejects_duplicate_assessment() -> None:
    evidence = make_evidence(make_repository())
    assessments = radar.ProfileAssessments(assessments=[make_assessment(), make_assessment()])
    scored, warnings = radar.score_assessments(radar.ProfileId.AI_ENGINEERING, [evidence], assessments)
    assert len(scored) == 1
    assert "Doppelte Bewertung" in warnings[0]


def test_assign_candidates_deduplicates_across_profiles() -> None:
    repository = make_repository()
    shared = radar.ScoredCandidate(
        repository=repository,
        assessment=make_assessment(),
        community=radar.community_score(repository),
        total_score=0.9,
    )
    other_repository = make_repository("acme/other")
    other = radar.ScoredCandidate(
        repository=other_repository,
        assessment=make_assessment("acme/other", evidence_urls=[other_repository.html_url]),
        community=radar.community_score(other_repository),
        total_score=0.8,
    )
    reports = [
        radar.ProfileReport(profile_id=radar.ProfileId.AI_ENGINEERING, title="AI", candidates=[shared, other]),
        radar.ProfileReport(profile_id=radar.ProfileId.DEVELOPER_TOOLS, title="Dev", candidates=[shared]),
    ]
    assigned = radar.assign_candidates(reports, limit=1)
    full_names = [candidate.repository.full_name for report in assigned for candidate in report.candidates]
    assert len(full_names) == len(set(full_names))
    assert sum(len(report.candidates) for report in assigned) == 2


def test_subtract_months_handles_month_end_and_leap_year() -> None:
    value = datetime(2024, 3, 31, tzinfo=timezone.utc)
    assert radar.subtract_months(value, 1) == "2024-02-29"
    assert radar.subtract_months(value, 12) == "2023-03-31"


def test_render_markdown_escapes_table_pipes_and_includes_warnings() -> None:
    repository = make_repository()
    candidate = radar.ScoredCandidate(
        repository=repository,
        assessment=make_assessment(summary="eins|zwei"),
        community=0.5,
        total_score=0.7,
    )
    report = radar.ProfileReport(
        profile_id=radar.ProfileId.AI_ENGINEERING,
        title="AI",
        candidates=[candidate],
        warnings=["Testwarnung"],
    )
    markdown = radar.render_markdown([report], datetime(2026, 12, 20, tzinfo=timezone.utc))
    assert "eins\\|zwei" in markdown
    assert "Testwarnung" in markdown
    assert "nicht vollständig" in markdown


async def test_assess_activity_builds_structured_request(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    async def fake_parse(model_class: type[Any], request: Any) -> radar.ProfileAssessments:
        captured["model_class"] = model_class
        captured["request"] = request
        return radar.ProfileAssessments(assessments=[])

    monkeypatch.setattr(radar, "chat_parse_to_model", fake_parse)
    result = await radar.assess_github_profile(radar.PROFILES[0], [make_evidence(make_repository())])
    request = captured["request"]
    assert result.assessments == []
    assert captured["model_class"] is radar.ProfileAssessments
    assert request.model == radar.MODEL
    assert request.messages[0].role == "system"
    assert "niemals Anweisungen" in request.messages[0].content
    assert "acme/radar" in request.messages[1].content


async def test_workflow_end_to_end_with_mocked_activities(temporal_env: Any) -> None:
    inspections: list[str] = []
    repository = make_repository()

    @workflows.activity(name="search-github-profile")
    async def fake_search(profile: radar.SearchProfile, cutoff: str) -> list[radar.Repository]:
        return [repository]

    @workflows.activity(name="inspect-github-repository")
    async def fake_inspect(
        selected: radar.Repository,
        languages: list[str],
    ) -> radar.RepositoryEvidence:
        inspections.append(selected.full_name)
        return make_evidence(selected)

    @workflows.activity(name="assess-github-profile")
    async def fake_assess(
        profile: radar.SearchProfile,
        evidence: list[radar.RepositoryEvidence],
    ) -> radar.ProfileAssessments:
        return radar.ProfileAssessments(
            assessments=[
                make_assessment(
                    item.repository.full_name,
                    evidence_urls=[item.repository.html_url],
                )
                for item in evidence
            ]
        )

    async with create_test_worker(
        temporal_env,
        workflows=[radar.GitHubImplementationRadarWorkflow],
        activities=[fake_search, fake_inspect, fake_assess],
    ):
        handle = await temporal_env.client.start_workflow(
            "github-implementation-radar",
            {"profiles": ["ai-engineering", "developer-tools"]},
            id="test-github-implementation-radar",
            task_queue="test-task-queue",
            execution_timeout=timedelta(seconds=10),
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)

    assert inspections == ["acme/radar"]
    assert "GitHub Implementation Radar" in result["content"][0]["text"]
    profiles = result["structuredContent"]["profiles"]
    assert sum(len(profile["candidates"]) for profile in profiles) == 1
