**reForge on Gradio 6.33.0** · [Ported extensions](#ported-extensions) · [Built-in features](#built-in-features) · [Third-party compatibility](#tested-third-party-upstream-extensions) · [Development guide](@wiki/Extension-development)

## Install a port

1. Find the extension below. Follow the repository in the first column and copy its URL. The upstream column identifies the original project.
2. In reForge, open **Extensions → Install from URL**, paste the URL and install. The default branch already points to the reForge port.
3. Disable the original extension if you have both copies, then restart the WebUI. Open the relevant tab to load its controls.

Use [discussion #510](@repo/discussions/510) for port requests and compatibility reports. Include the extension name, branch and steps that reproduce the issue.

### Recent integrations

* **MAGI-2 and Irodori TTS** have standalone tabs. Their REST endpoints use reForge's API settings. Update the core together with these extensions. Irodori tag suggestions work through the UI session even with REST disabled.
* **Regional Boxes** can write a timeline directly into the MAGI-2 prompt. Set the dimensions and duration in that tab. The optional variant control expands simple `{sun|rain}` choices.
* **SnapRef** can stream reference banks for Anima and MOSS. For Refrain, disable that separate panel and use Refrain's own reference cards.

## Ported extensions

<!-- content -->
