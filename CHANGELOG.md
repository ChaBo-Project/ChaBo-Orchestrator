# Changelog

## [0.9.5](https://github.com/ChaBo-Project/ChaBo-Orchestrator/compare/chabo-rag-orchestrator-v0.9.4...chabo-rag-orchestrator-v0.9.5) (2026-12-11)


### Features

* add circuit breakers to LLM fallback chains ([341c62c](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/341c62c09845da5e98fc957355a05a9ad346d495))
* add LLM profiles, fallback chains and circuit breakers ([2f27f42](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/2f27f4231382486d6b984ba1eb77aa69e1b025c0))
* add named LLM profiles ([4a7a3f8](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/4a7a3f84336e41875020b6d49e109f43af9832f2))
* add opt-in trusted managed-context adapter ([3447e89](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/3447e896392b5590b9a7e4f925083f343b67a13e))
* add per-task LLM fallback chains ([fe1d489](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/fe1d489212fd89b1e5112fc2770f7eb22a1c3422))
* add test-runner, change-reviewer and security-auditor agents ([63b6727](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/63b6727ffa4fbf219db2b9e9eb671b860f1ac066))
* add test-runner, change-reviewer and security-auditor agents ([#96](https://github.com/ChaBo-Project/ChaBo-Orchestrator/issues/96)) ([62fb0e1](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/62fb0e151b16b8d10e26f1a1fbc5f2f6c14c14b8))
* build LLM clients with init_chat_model and CHAT_MODEL_KWARGS ([b59f75e](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/b59f75ee63f50719d1cabf709f7d04bffb4d0cae))
* check each LLM profile once at startup, never waking endpoints ([2bafa6b](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/2bafa6bec073b0951c7cbd1208719d195937d364))
* control reasoning and pass model settings through CHAT_MODEL_KWARGS ([07f497c](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/07f497c61d3029ebf186abd6eb353dc5f4dea91b))
* let process_query_streaming return the final graph state ([d7f34bd](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/d7f34bd5c2b6865b5fb2cd5ea8d2bc7965c9dba4))
* make managed-context limits configurable via [managed_context] ([234f9b4](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/234f9b45c6932a7f5eaeb2cf4ce5a7e4c3a8ad90))
* make RAGAS eval tool provider-agnostic and self-contained ([840ffba](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/840ffbad0865b9391e29679d99132ba2f519137a))
* record eval query rewrites and filters ([27763d6](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/27763d6a398dcf8bc81852bd4f3afbd3db202449))
* record eval query rewrites and filters ([37e3ad3](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/37e3ad329613698e3202468f507955876a2af036))
* record instance version in RAGAS runs and warn on mismatch ([323cd19](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/323cd194dbd4787882e9c5e769d1bac422a86dfe))
* record orchestrator version in RAGAS eval runs ([9ee431a](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/9ee431a01a03e8f72dd7fe79ce0515d8c7f8baea))
* report orchestrator version in /health and /eval-query ([a541ef6](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/a541ef6846949bcffbded4abc9c79754318c8016))
* support openai, HF router and OpenAI-compatible RAGAS judges ([0e99dd8](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/0e99dd86f64ecf4a4b814dd0eb3e34e4773c8401))
* wake scale-to-zero endpoints early in a fallback chain ([9900d2d](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/9900d2dba9e65166e985b1660667b0013b86d3d2))
* warn at startup when an HF LLM config won't take effect ([3e0174e](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/3e0174e69bcc167108b7119cf933e337e1873f24))
* warn when reasoning empties or leaks into an answer ([5d8244e](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/5d8244e7ad7394ed82a37a4f55aaad2c0ea74bfe))


### Bug Fixes

* **auth:** reject non-ASCII managed-context credentials ([0a3bc67](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/0a3bc679cc8ad8d0f59afbad2617cb1daf4d125b))
* bound managed-context body before buffering and record supplied retrieval outcome ([d4e5fdd](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/d4e5fdd0c03ae4213148bd450b06eae78974103e))
* check the effective LLM token limit at startup ([821e371](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/821e3715efb4f2b39720ca77019343d83067b775))
* clarify RAGAS version warnings and health response ([a3cf317](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/a3cf3171abb9df27a1fde37f7ff62fafa0584a01))
* close provider streams when breaker steps stop early ([c7a52b1](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/c7a52b1a4502bb09033b424b80bf8ec7024ff7cb))
* config inline comments and gradio Qdrant url scheme ([#50](https://github.com/ChaBo-Project/ChaBo-Orchestrator/issues/50) items 4 and 5) ([0253140](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/0253140763ec8b645550a4a25623114529d75db7))
* ignore disconnects, look up model names per step, name the profile on a missing key ([c89b139](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/c89b1399bd3a6baf11035d252d32affa55cf0770))
* ignore NaN RAGAS scores in run averages ([1260009](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/1260009dd78e0d184e4687e3280662da04275565))
* keep local absolute paths out of RAGAS run records ([de1915f](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/de1915fa27ece0cf87394f312256fdd08a2ed6a4))
* look up the served model name lazily, never when building a client ([3001bba](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/3001bba8253c31b795eed018e03644cf748c00c0))
* make RAGAS Mode B runs isolated and fail cleanly ([8af3a47](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/8af3a475d3ee41d0c4cdead6cc415cc00adb0e84))
* parse export and trailing comments in deploy.env ([26615e1](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/26615e110861cc38363e69e6e3eb615136ec9352))
* parse RAGAS test set quotes and Excel booleans correctly ([0da9670](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/0da967082874837e3d02a6b73a50308fd93570e1))
* point Dependabot at tests/eval/ragas and group security updates ([ae1ef12](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/ae1ef120364c8f49d569efca36853b684f8024ef))
* prevent LLM fallback naming collisions ([6426686](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/6426686414f85320fc0bbfcdcb424eda5f67ed19))
* private-only reports for security-auditor and explicit preflight for test-runner ([e327fbd](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/e327fbd0c299f7c1d2b0f71988aecbe862b5550d))
* record mixed RAGAS runs and warn once ([f4fad96](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/f4fad96cceb6f1578b65232d14a5dc4c190d13d0))
* rediscover the served model after endpoint startup ([181b791](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/181b79125d92ac2e3a0aae3de0278926add3e526))
* refuse remote plain-http eval endpoints, support private HF Spaces ([aeecf30](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/aeecf30b06a50f2ee1236069ba33ac2ff6ca79d5))
* report eval answers blocked without a notice ([17c0751](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/17c07512bf706cc6f1cf9f6ea6b7f6649e18c4f8))
* report generation and retrieval failures as failures, not answers ([e0f6c37](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/e0f6c3708fb6829a021d1c298cb51b58920953a7))
* report no serving model when all fallback steps fail ([d5f93d2](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/d5f93d22cb6cfb8033230b7b20a2a60cc0e0d253))
* require credential-free environment for test-runner ([a23d3a6](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/a23d3a67e3b0a0cd471c1745922c77f2632e0e44))
* return HTTP 503 for non-streaming pipeline failures ([e9497e7](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/e9497e7b6c6b3d32922676c6e6fb37672eff961b))
* send all Qdrant wrapper inputs in the deployed retrieval test ([8318d47](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/8318d47d400dc5545e453a55a71e5bc41dcf4bfa))
* send all Qdrant wrapper inputs in the deployed retrieval test ([2619007](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/2619007f5534d469fb88692dcc470280e30fc115))
* strip inline # comments in config and require a scheme for gradio Qdrant url ([f1d9602](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/f1d9602270343d86d2a7451c4b2b228842441007))
* use a safe message for missing profile credentials ([d7255b2](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/d7255b2781fadbac9f6f605530309e07c1249ca7))
* use Gradio 6 token argument for Qdrant client ([7443278](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/74432789a8036529ad3a548d55aaa668746155bc))
* validate model selection and Azure token limits ([98011fd](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/98011fd092b9e40c537bda1d5a13640b9d60fc9c))
* validate RAGAS judge connections and eval inputs ([90c1d4f](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/90c1d4f64814bad3637a5813c30fda86498bbb7b))

## [0.9.4](https://github.com/ChaBo-Project/ChaBo-Orchestrator/compare/chabo-rag-orchestrator-v0.9.3...chabo-rag-orchestrator-v0.9.4) (2026-11-10)


### Features

* add opt-in Hugging Face router provider ([96f7b21](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/96f7b21a02d563d7200d41e46c2817ab75ce45aa))
* add opt-in Hugging Face router provider ([9cdc2de](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/9cdc2de6028ccbd0cdf8821c1f67977913698799))
* add SOURCES_DISPLAY to list cited or all retrieved sources ([a696734](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/a6967347bea4eb3ef2fb643f8aa8a3c0261e8c28)), closes [#63](https://github.com/ChaBo-Project/ChaBo-Orchestrator/issues/63)
* move follow-up policy out of BASE_PROMPT into optional instance_user_instructions ([83ecb8f](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/83ecb8fc9edb1167687dda6c5eed08827ed2e860))


### Bug Fixes

* accept only the citation formats the prompt asks for ([787045c](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/787045c71ecac24b20a28993a620dd890341de3f)), closes [#63](https://github.com/ChaBo-Project/ChaBo-Orchestrator/issues/63)
* align the OpenAI citations array with citation numbers ([48fa31a](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/48fa31a6d438bd0af708cc7997631acf7a25cf57)), closes [#63](https://github.com/ChaBo-Project/ChaBo-Orchestrator/issues/63)
* clarify follow-up policy and use friendly invitations ([1b188e0](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/1b188e0458fcc78b803e8c7048648d29eaa9a877))
* improve chatbot tone and handling of missing information ([2fecd73](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/2fecd731d29c1f19df5319def53bda30276f63c3))
* improve chatbot tone when information is missing ([139c512](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/139c51293b09e68ab9a1bbce07a751fbfee7f986))
* keep each source's citation number in the source list ([585c890](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/585c890d895ca405f5af24fe88c6dd031a356623)), closes [#63](https://github.com/ChaBo-Project/ChaBo-Orchestrator/issues/63)
* keep simple chatbot answers concise ([34aa7c0](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/34aa7c0097d45cc999bfc37fea3b922cbad656bf))
* keep tone improvement focused on friendly responses ([b82a99d](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/b82a99d7fa257c62f98401c26e90fd2cd64042c6))
* label sources with their citation numbers ([9171f31](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/9171f31d3356821a971f1b3e0caed2798d3d8aab))
* label sources with their citation numbers (update of [#83](https://github.com/ChaBo-Project/ChaBo-Orchestrator/issues/83)) ([2cfb43d](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/2cfb43d4cbfd84ce5a23cb1b428f2ebfac949ac8))
* make follow-up suggestion policy explicit ([588d945](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/588d9451a618da0cf7cb507d857628d9ba848612))
* match follow-up heading and question to user language ([716eb9d](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/716eb9d117f6de8dbbd720b0a46c67a0f411ef6e))
* move follow-up policy to final model input ([21bcb9c](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/21bcb9c62c4d754925e0ba3ef668fcff6e3bbde0))
* phrase follow-up suggestions as friendly invitations ([5926400](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/5926400320f028b928b152abbfe7892c636517a0))
* preserve source positions for answer citations ([aba0dbc](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/aba0dbc9a4fee8a7feb135399f67a8128fda6f57))
* print the citation number on each markdown source line ([e6e55c5](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/e6e55c56a2ab385f03c8ce1222036c820b915780)), closes [#63](https://github.com/ChaBo-Project/ChaBo-Orchestrator/issues/63)
* recognise citation ranges like [1-3] ([6b00659](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/6b00659a4cdcd0c8e271cedbe0f47bb15c8ba3fb)), closes [#63](https://github.com/ChaBo-Project/ChaBo-Orchestrator/issues/63)
* reinforce conditions for omitting follow-up invitations ([198558b](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/198558bfe6e1e0027bae90cf03b551c1e1073e5e))
* reinforce follow-up policy at end of model input ([4099495](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/409949558c78cbfaaa2f0f39fe6a68a0299d479a))
* remove duplicate follow-up prompt reminder ([c622e1d](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/c622e1dc301f3f3658d5203b7c208bdf92484b0c))
* simplify follow-up decision rules ([24d0183](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/24d01838c78b42faefdde5f740948a24425d6e0b))
* simplify shared guidance for missing information ([de33900](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/de33900cf1477bc48dd089c49a1eb5de1e3700e1))

## [0.9.3](https://github.com/ChaBo-Project/ChaBo-Orchestrator/compare/chabo-rag-orchestrator-v0.9.2...chabo-rag-orchestrator-v0.9.3) (2026-10-24)


### Features

* add optional per-task chat_template_kwargs to turn off model reasoning ([75415bc](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/75415bcaf1515abea66a3f396dbddf5345153b79)), closes [#71](https://github.com/ChaBo-Project/ChaBo-Orchestrator/issues/71)
* add readable process and execution logs ([e656be1](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/e656be1462ff78bf42975fe0d5e83fdf44a18579))
* clarify generation outcomes and add stage timing logs ([29cafeb](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/29cafeb56630a22c310c31957b67ba53329a4c1c))
* complete readable execution logging with retention and tests ([3ce6131](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/3ce61310e791b080d52ca52e77f11cec2b2e5061))
* make file logging opt-in and close diagnostic gaps in execution logs ([a1c3b93](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/a1c3b9301da63598e74b6fddac4ec05296b6b918))
* support hybrid retrieval with [qdrant] mode = gradio ([061f842](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/061f8422a9d7dfaf6fb527c3fbbcd730fe17bc78))
* use the collection's stored BM25 recipe for hybrid query encoding ([3863e91](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/3863e91622f683a222cd9d757f76be0b2a91eb94))


### Bug Fixes

* don't fail startup while the gradio Qdrant Space is still loading ([c40332a](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/c40332abad5f363714966f74a29a735f740eecf5))
* preserve logging fallback and capture startup exceptions ([4cf6f35](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/4cf6f35481bb774ec5c6593018ac57ee5edd76c7))
* preserve retrieval logging context and exclude logs from image ([cc69e51](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/cc69e51e13a8c3a1663f9dcc4d464f5eed6faccb))
* remove query strings from access logs ([2494be9](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/2494be9b2462361a942b0811b69612ab3fe5135c))

## [0.9.2](https://github.com/ChaBo-Project/ChaBo-Orchestrator/compare/chabo-rag-orchestrator-v0.9.1...chabo-rag-orchestrator-v0.9.2) (2026-10-06)


### Features

* Generic API for UIs v0 ([95d3889](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/95d3889008ae37ee82166bc8d274ce7232633426))


### Bug Fixes

* add instance_config.example ([d591e64](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/d591e64715971c10ca2224db4a0d368f3b6fe878))
* changed config parameter name to 'app_config' for node injection (langgraph reserves this and a few other names and was overwriting our parameter). ([f145a8d](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/f145a8d8dd8c98d564d070c2c94aff67d567f847))
* completions non-streaming branch exception handling added; completions multi-attachement restriction (max 1 per turn); config loaded only once in main.py and downstream access from memory ([d14bd62](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/d14bd6237eb254c5b3495ff5b5c2d232b7797049))
* docker compose clenup, the folder was re introduced accidentally by PR[#51](https://github.com/ChaBo-Project/ChaBo-Orchestrator/issues/51) ([284d793](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/284d793e0ec7a9c922fc9bc7bf2aa8e61757f88e))
* fail fast when azure provider has no valid endpoint (closes [#60](https://github.com/ChaBo-Project/ChaBo-Orchestrator/issues/60)) ([641a3cc](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/641a3ccbddffdc2cef9b84ee0b89b86c4f62a42e))
* fail fast when azure provider has no valid endpoint (closes [#60](https://github.com/ChaBo-Project/ChaBo-Orchestrator/issues/60)) ([29f6bb6](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/29f6bb6100bd9543f47525382aa97f07c1bbe91a))
* params.cfg updated to generic values whcih drifted due to PR merge earlier, further the instance_config.example/params.override.cfg is built using root params.cfg file and tempalate wording removed. ([e05024f](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/e05024fe3357383b30f03ce8700269f80ad6dd2c))
* pass rewritten query to generator ([0e431b6](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/0e431b6abcfaa62dda0de682eb13016cd39642ba))
* pass rewritten query to generator ([f09485a](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/f09485ad59fb299e745cd0c43d1b15a30f384f49))
* pass rewritten query to generator as interpretation so that user instructions are not lost ([a6e489e](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/a6e489e853c6e41f950f43db562580e5e55f0053))
* removed doc store as it was not serving any real purpose ([242ef1a](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/242ef1acc53fd0ea63bd688648ed48b0557862e0))
* removed erroneous mention of document store in DEVELOPER.md (this was a refernce to an interim solution file uploads with completions API - since abandoned) ([3f54da2](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/3f54da277d879e06f43f1d2775b10669f71d06e4))
* removed pytest import from openai ci test (originally included for document store - since removed) ([817ab88](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/817ab88a521762dc2ce84600c40bed0b6a108098))
* Restored base params.cfg ([34c5796](https://github.com/ChaBo-Project/ChaBo-Orchestrator/commit/34c579630aa08320b765e320e8e18466eb84b41f))

## [0.9.1](https://github.com/ChaBo-Project/ChaBo-Orchestrator/compare/chabo-rag-orchestrator-v0.9.0...chabo-rag-orchestrator-v0.9.1) (2026-08-06)

### First release of ChaBo-Orchestrator
