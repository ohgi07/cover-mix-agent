# 보컬 에디팅 기술 검토와 단계별 계획

- 작성: 2026-12-07, 저장소 HEAD `81997f4`
- 입력: 사용자 제공 보고서 `cover-mix-agent-technical-review-2026-12-07.md`(이하 "보고서")
- 상태: 검토안. 사용자 승인 범위는 **2단계(기존 `apply_pitch_correct.py` 수정)만**이다(2026-12-07). 나머지 단계는 승인 대기다. 같은 날 사용자 요청으로 RMVPE를 실측했다(F10, 2-1절).
- 표기: **[검증]** 이번에 직접 실행·조회해 확인함 / **[문서]** 공식 문서·소스에서 읽음, 실행 안 함 / **[가설]** 실험으로 판정할 예상 / **[판단]** 근거를 밝힌 결정 제안

## 0. 결론

1. "무엇을 얼마나 움직일지"(원곡 기준 정렬, 음표 분석, 편집 결정, 접합, 검증)는 직접 개발하고, 합성은 검증된 엔진에 맡긴다. 원곡 보컬을 기준으로 커버 보컬을 고치는 규칙을 제공하는 라이브러리는 없다.
2. 기본 렌더 엔진은 Praat(parselmouth) 직접 호출, 대안은 Rubber Band R3(pedalboard)이다. 둘 다 이미 설치돼 있다. 최종 선택은 블라인드 청취로 한다.
3. libsonare(보고서 1순위)는 Windows용 Python 배포본이 없고 1인 프로젝트다. WASM(Node.js) 경로로 같은 조건에서 비교 후보로만 둔다. 다운로드에 사용자 승인이 필요하다.
4. 이 PC(2코어 i3-3217U, RAM 4 GB, GPU 없음)에서 음높이 분석은 RMVPE(ONNX)를 쓴다(F10). 처음에는 신경망을 통째로 보류했으나, 분석 모델은 ONNX로 감당할 수 있음을 실측했다. 소리를 만드는 신경망(보코더)은 계속 보류한다.
5. 플러그인은 보컬 편집의 핵심 경로가 아니다. 설치된 VST3가 없다. 멜로다인은 자동화 경로가 없으므로, 소유 시 사람이 편집한 WAV를 받는 수동 경로만 둔다.
6. 기존 `apply_pitch_correct.py`는 pYIN의 거친 음정 곡선을 절대 목표로 강제한다. 그래서 무보정에서도 목소리가 바뀐다(아래 F9).

## 1. 직접 검증한 사실

| ID | 항목 | 결과 |
|---|---|---|
| F1 | 실행 환경 | i3-3217U(2코어/4스레드, AVX2 없음), RAM 4 GB, Windows 10. WSL·MSVC 없음. MinGW gcc/cmake, Node.js 있음 [검증] |
| F2 | 플러그인·DAW | VST3 폴더 없음, 멜로다인·DAW 없음. Audacity 4, MuseHub [검증] |
| F3 | libsonare 배포 | 2.0.0 파일 3개: macOS arm64, Linux x86_64·aarch64 wheel. Windows wheel·sdist 없음 [검증, PyPI JSON] |
| F4 | libsonare 성숙도 | 2026-01 생성, 스타 34, 기여자 1명, 플랫폼 Linux·macOS·WASM, 범위가 분석·믹싱·마스터링·신스·DAW까지 [검증, GitHub API] |
| F5 | libsonare 보컬 편집 | `VocalEditSession` 실재 [문서]. 기능 목록은 아래 참고 |
| F6 | libsonare npm | `@libraz/libsonare` 2.0.0, Apache-2.0, 압축 해제 26.5 MB, 의존성 없음 [검증] |
| F7 | 기타 후보 | python-stretch(MIT)는 cp312 win wheel 있음. pyworld는 cp312 Windows wheel 없음. synctoolbox는 librosa<1.0·numba<0.66 요구로 현재 venv와 충돌 [검증] |
| F8 | 기존 도구 문제(보고서 지적분) | 아래 목록 참고. 모두 사실 [검증, 소스] |
| F9 | 기존 경로가 pYIN 곡선을 강제함 | 실제 보컬에서 무보정(strength 0)인데도 경계 오차 p95가 134센트였다(Praat 직접 42센트). 처음에는 "무성 구간 0 Hz 점이 음정을 끌어내린다"고 추정했지만, 시험 결과 Praat은 그 구간을 원래 음정으로 남겼으므로 **이 추정은 틀렸다**. 확인된 원인은 두 가지다: strength 0에서도 재합성한다. pYIN 곡선(10센트 분해능, 경계에서 번짐)을 절대 목표로 강제한다(음정이 맞는 비브라토 음을 strength 0.01로 처리했을 때 2.1센트 RMS 변형. Praat 무변경 재합성은 약 1센트). [검증] |
| F10 | RMVPE 실행 가능성 | onnxruntime 1.32.0(MIT)과 PyTorch 2.15.0 모두 AVX2 없는 이 CPU에서 동작한다. RVC 배포 가중치 `rmvpe.pt`(fp16 저장, 9042만 매개변수, 181 MB)와 `rmvpe.onnx`(fp32, 362 MB)는 같은 결과를 낸다. 커버 보컬 전곡(233.8초)을 ONNX로 처리하는 데 69초(실시간의 0.30배), 최대 메모리 1.08 GB가 들었다. 수치는 2-1절 [검증] |

**F5 libsonare 세션이 다루는 것:**
- 음표 중심·드리프트·비브라토 분리
- 분할·병합
- 출력 위치·길이
- 포먼트, 게인
- 외부 F0
- 되돌리기
- 편집 안 한 프레임 통과
- `alignTakeToReference`

재합성은 "grain by grain"이라고만 적혀 있다.

**F8 보고서가 지적한 기존 도구 문제:**
- Hz 공간 혼합
- 정수 MIDI로 먼저 반올림하고, 동률이면 아래 음 우선
- `voiced_prob` 미사용
- strength 0에서도 재합성
- 스테레오를 모노로 복제
- 80–600 Hz 고정

## 2. 엔진 실측

신호등 보컬 131.5–139.5 s, 유성 93%. 구절 전체를 +40센트 이동했고, 음 높이는 pYIN(10 ms)으로 다시 쟀다.

| 지표 | 현재 도구(psola) | Praat 직접 | Rubber Band R3 |
|---|---|---|---|
| 무보정: 경계 음정 오차 p95 | 134 c | 42 c | 0 c(통과) |
| 무보정: 표현 보존 r | 0.924 | 0.983 | 1.000 |
| +40c: 실제 이동 중앙값 | +40 c | +40 c | +40 c |
| +40c: 내부/경계 오차 p95 | 30 / 80 c | 29.5 / 56 c | 29.5 / 53 c |
| +40c: 표현 보존 r | 0.937 | 0.972 | 0.975 |
| 왕복(+40→−40) LSD | 8.14 dB | 6.83 dB | 8.01 dB |
| 8초 처리 시간 | 3.9 s | 0.28 s | 1.8 s |

- 현재 도구 경로가 모든 지표에서 가장 나쁘다.
- Praat과 R3는 음정 정확도가 비슷하고 손상의 성격만 다르다. 청취로 결정해야 한다.
- 블라인드 클립: `covers/신호등/experiments/engine-spike/clip_A~D.wav`(−23 LUFS). 정답 키 파일이 같은 폴더에 있다.

## 2-1. RMVPE 실측 (2026-12-07)

입력은 세 가지다.
- 신호등 커버 보컬 131.5–139.5 s
- 원곡 보컬 분리본의 같은 소절(130.43 s부터 8 s)
- 위 분리본에 inst를 보컬 RMS 대비 −20, −10, 0 dB로 섞은 것. "원곡 − inst"의 잔여 반주와 분리 안 한 원곡을 흉내 낸 것이다.

음높이는 10 ms 간격으로 비교했다. 가중치는 Hugging Face `lj1995/VoiceConversionWebUI`(MIT)에서 받았고, SHA-256이 저장소 값과 일치했다. 전처리(멜)는 RVC `infer/rmvpe.py`를 numpy로 옮겼고, RVC의 torch 구현과 최대 3.8e-4(로그 멜) 차이였다.

**원본(.pt)과 ONNX: 같다**

| 구절 | 유성 판정 불일치 | 음높이 차이 중앙값 / 최대 |
|---|---|---|
| 커버, 원곡 분리본, inst −20·−10 dB | 0프레임 | 0.01 c / 0.06–0.41 c |
| inst 0 dB | 0프레임 | 0.01 c / 1프레임만 242 c (두 후보가 거의 동률) |

**비용**

| 지표 | ONNX | 원본(PyTorch) |
|---|---|---|
| 8초 추론 | 2.3 s(실시간 0.28배) | 3.8 s(0.47배) |
| 전곡 233.8초 추론 | 69 s(0.30배), 20초 단위로 나눠 처리 | 측정 안 함 |
| 모델 불러오기 | 2.6–9.3 s | 19 s |
| 최대 메모리(커밋) | 8초 0.85 GB, 전곡 1.08 GB | 8초 1.10 GB |
| 설치 크기 | onnxruntime 16.7 MB 패키지 | torch 폴더 489 MB |

**깨끗한 보컬에서 트래커 간 일치** (둘 다 유성인 프레임)

| 비교 | 커버: 중앙값 / p95 / 50 c 이내 | 원곡 분리본: 중앙값 / p95 / 50 c 이내 |
|---|---|---|
| RMVPE–Praat | 1.7 c / 15 c / 99.0 % | 1.8 c / 21 c / 97.9 % |
| RMVPE–pYIN | 5.6 c / 41 c / 95.9 % | 6.6 c / 104 c / 88.6 % |
| pYIN–Praat | 4.6 c / 30 c / 96.9 % | 5.5 c / 62 c / 92.0 % |

원리가 전혀 다른 RMVPE(신경망)와 Praat(자기상관)이 1–2센트로 일치했다. pYIN만 떨어져 있다. 일치가 곧 정확도는 아니지만, pYIN 쪽 차이는 10센트 단위 양자화와 경계 번짐(F9)과 맞아떨어진다. [검증, 해석은 추론]

**반주 섞임에 대한 강건성**

기준은 깨끗한 분리본에서 세 트래커가 30 c 이내로 일치한 563/801 프레임의 중앙값이다. 수치는 그 프레임 중 50 c 이내로 맞힌 비율이다.

| 입력 | RMVPE | pYIN | Praat |
|---|---|---|---|
| inst −20 dB | 100 % | 100 % | 100 % |
| inst −10 dB | 100 % | 97.5 % | 96.6 %(옥타브 오류 2 %) |
| inst 0 dB | 99.8 %(오차 중앙값 2.5 c) | 0 % | 16.7 %(옥타브 오류 72 %) |

**판단**
- 분석용 F0는 RMVPE ONNX를 쓴다. 원본과 결과가 같고, 더 빠르고 가볍다. 단 모델 파일(362 MB)은 저장소 밖에 두고 경로를 설정으로 받는다.
- "원곡 − inst" 기준에서 RMVPE는 잔여 반주에 거의 영향을 받지 않았다. 분리하지 않은 원곡에서도 보컬 음높이를 따라갈 가능성이 있다. [가설: 재합성한 혼합 한 구절로만 시험했다. 실제 원곡 믹스에는 코러스·화음·이펙트가 있다]
- 한계:
  - 곡 하나, 8초 구절 하나에서 쟀다.
  - 기준 프레임은 세 트래커가 이미 일치한 "쉬운" 프레임이다. 음 경계나 자음 근처는 빠져 있다.
  - 전곡 메모리 1.08 GB는 이 PC의 남은 RAM(측정 시 0.6–1.1 GB)과 비슷하다. 다른 무거운 작업과 동시에 돌리지 않는다. 필요하면 나눠 처리하는 단위를 줄인다.

## 3. 보고서 권고에 대한 판단

| 보고서 권고 | 판단 |
|---|---|
| libsonare 최우선 실증 | 수정: 후보로 유지하되 1순위에서 내림. WASM으로 같은 조건 비교 |
| 기존 PSOLA를 기준선으로 보존 | 수정: 기존 경로는 F9 버그가 있다. 기준선은 Praat 직접 |
| 기존 피치 보정 회귀 수정 | 동의, F9 추가 |
| RMVPE·GAME·신경 보코더 | RMVPE는 ONNX로 채택(F10, 2-1절). GAME과 신경 보코더는 보류(F1) |
| 무료 VST 6종 스모크 테스트 | 연기(F2). 믹싱 음질용만, 사용자가 설치할 때 |
| 멜로다인 | 수동 경로만 |
| 원곡 기반 음표 목표, 원곡 F0 복사 금지 | 동의 |
| `vocal_edits.json`을 편집의 원천으로 | 동의 |
| MCP·GUI·ARA 후순위 | 동의 |
| 상용 SDK | 보류 |

## 4. 아키텍처

```text
cover vocal(불변) + reference(원곡 보컬 스템 또는 원곡−inst)
 vocal_notes.py      F0(RMVPE ONNX, Praat 교차)·유성·음표·중심/드리프트/비브라토 → notes.json
 vocal_reference.py  기준 품질 점수 → 전역 오프셋 → 밴드 DTW → 음표별 목표·타이밍 → edits.json 제안
 vocal_edit.py       edits.json 검증 → 편집 구간만 렌더(_vocal_render: praat | rubberband)
                     → 원본에 크로스페이드 접합 → 검증 지표 → edited.wav + report.json
 cover_mix.py        edited.wav를 입력으로, 편집 출처(원본·edits 해시) 기록
 cover_compare.py    같은 음량 비교 → 사용자 청취·승인
```

## 5. 단계별 계획

1. **엔진 결정 실험:** 신호등 3개 구절, 실제 음표 단위 편집. Praat, R3, (승인 시) libsonare WASM을 블라인드 청취로 비교한다.
2. **기존 `apply_pitch_correct.py` 수정:** F8 + F9. **승인됨.**
3. **분석 도구:** `vocal_notes.py`.
4. **기준·정렬 도구:** `vocal_reference.py`.
5. **편집·렌더 도구:** `vocal_edit.py`, 접합, 검증 지표, `cover_mix` 연계.
6. **신호등 적용:** 청취 승인.
7. **조건부 확장:** 더블·화음 정렬, 큰 이동, 필요할 때 설치하는 무료 플러그인(사용자 허락, 2026-12-07), `apply_pitch_correct.py`의 두 번째 의견을 pYIN에서 RMVPE로 교체.

## 6. 위험과 미검증 가설

- [가설] 편집 구간만 렌더해 접합하면 경계가 들리지 않는다.
- [가설] 커버와 원곡의 음절 대응이 반복 가사에서 틀릴 수 있다. 신뢰도가 낮은 음표는 편집하지 않는다.
- [위험] RAM 4 GB. `cover_mix`는 보컬 1개로 약 2.6 GB를 썼다.
- [미검증] libsonare의 음질과 WASM 경로의 속도.
- [한계] 에이전트는 소리를 듣지 못한다. 채택 결정에는 사용자 청취가 필요하다.

## 출처

- libsonare: [GitHub](https://github.com/libraz/libsonare), [보컬 편집 문서](https://libsonare.libraz.net/docs/editing/vocal-editing), [PyPI](https://pypi.org/project/libsonare/)
- [Sync Toolbox](https://pypi.org/project/synctoolbox/), [JOSS](https://joss.theoj.org/papers/10.21105/joss.03434.pdf)
- RMVPE: [논문 arXiv 2306.15412](https://arxiv.org/abs/2306.15412), [코드 Dream-High/RMVPE (Apache-2.0, 가중치 미공개)](https://github.com/Dream-High/RMVPE), [가중치 lj1995/VoiceConversionWebUI (MIT)](https://huggingface.co/lj1995/VoiceConversionWebUI), [RVC 추론 코드 infer/rmvpe.py (MIT)](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
- [Celemony: REAPER ARA](https://helpcenter.celemony.com/M5/doc/melodyneEssential5/en/M5tour_ReaperARA_SpurenClips?env=reaper)
