import FreefallCore
import Testing
@testable import FreefallApp

@MainActor
@Suite struct SettingsLivePresetsTests {
    @Test func liveModelPresetsIncludeMiniCPMAndAreAcceptedByLiveProviders() {
        let specs = SettingsView.liveModelPresets.map(\.spec)
        #expect(specs.contains("minicpm:minicpm-o5-realtime"))
        #expect(specs.contains("gemini-live:gemini-live-1"))
        #expect(specs.contains("gemini-duplex:gemini-live-duplex-1"))
        #expect(specs.contains("openai-realtime:gpt-realtime-2.1"))
        for spec in specs {
            #expect(LiveProviders.forApp(spec) == spec)
        }
    }

    @Test func pickingMiniCPMLivePresetDisclosesModelBestAndRequestsModelBestKey() {
        let state = onboardingState()
        state.liveProvider = "minicpm:minicpm-o5-realtime"
        #expect(LiveProviders.forApp(state.liveProvider) == "minicpm:minicpm-o5-realtime")
        #expect(state.recipients(includeLive: true).contains("ModelBest"))
        #expect(BrainLaunch.brainKeyAccounts(provider: state.provider, liveProvider: state.liveProvider)
            .contains("MODELBEST_API_KEY"))
    }
}
