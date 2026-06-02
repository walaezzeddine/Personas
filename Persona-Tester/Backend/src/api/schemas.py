"""
Pydantic request / response models shared across all routers.
"""

from pydantic import BaseModel


class DeleteWebsiteRequest(BaseModel):
    id: str


class GeneratePersonasRequest(BaseModel):
    url: str
    num_personas: int = 3
    provider: str = "openai"
    analyzer_model: str | None = None
    generator_model: str | None = None
    output_dir: str = "Backend/data/personas"
    save_analysis: bool = False
    no_scraping: bool = False


class RunPersonaRequest(BaseModel):
    persona_id: str
    start_url: str | None = None


class RunPlaywrightTestRequest(BaseModel):
    persona_id: str
    start_url: str | None = None
    browser_name: str = "chromium"
    provider: str = "openai"
    model: str | None = None


class RunSavedPlaywrightScriptRequest(BaseModel):
    execution_id: str
    browser_name: str = "chromium"
    provider: str = "openai"
    model: str | None = None
    force: bool = False


class UpdatePlaywrightScriptRequest(BaseModel):
    generated_script: str


class UpdatePersonaActionsRequest(BaseModel):
    actions: list[str] = []


class GenerateActionsRequest(BaseModel):
    start_url: str | None = None
    provider: str = "openai"
    model: str | None = None
    temperature: float = 0.5
    use_saved: bool = False


class DemographicValue(BaseModel):
    id: str
    value: str
    weight: int


class DemographicField(BaseModel):
    id: str
    name: str
    label: str
    values: list[DemographicValue]


class TestConfigurationRequest(BaseModel):
    url: str
    numParticipants: int
    participantTask: str
    gherkinText: str = ""
    examplePersona: str = ""
    demographics: list[DemographicField]


class TestConfigurationAuthenticatedRequest(BaseModel):
    url: str
    numParticipants: int
    participantTask: str
    gherkinText: str = ""
    examplePersona: str = ""
    demographics: list[DemographicField]
    username: str = ""
    password: str = ""
    crawler_folder: str | None = None
    analyzer_provider: str | None = None
    analyzer_model: str | None = None
    timeout_seconds: int = 300
