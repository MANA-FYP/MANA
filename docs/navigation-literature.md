# Navigation literature review and improvement roadmap

## 1. Scope and how this was made

This note looks at what recent research says about the navigation side of MANA. MANA is a decision layer: middleware that turns sensor reports into stop, slow, go, ask and which-way-is-open decisions for an assistive device. The first host is a simulated wheel-and-track stair-climbing chair in ROS 2 and Gazebo, plus a phone demo for a person on foot. Five topics were searched: assistive navigation for blind and low-vision users, wheelchairs and tracked robots, perception of drops, stairs and glass, localisation, and decision-making and safety. 95 papers were noted. Two appear under two topics, so the table in section 2 has 93 unique rows. Most are from 2023 to 2026. A few older ones are kept because they are the standard reference for their idea (for example Trans4Trans 2021, KISS-ICP, FAST-LIO2, the 2019 freespace paper). **Read depth is shallow.** Most papers were read from the abstract or landing page, a minority in full, and a few from search summaries only. The numbers below are the authors' own headline claims. None were reproduced here. Where the notes saw no numbers, none are given. Many 2026 entries are arXiv preprints and are marked as such. Marks such as "verify" (a licence or detail written from memory) and "unverified" are kept as the notes made them. Nothing in this review has run on robot hardware, including MANA itself. When it says what a paper shows, read it as "the paper reports". Our own numbers come from `docs/results.md` and `src/mana_core/mana_core/decision.py` as of main on 29 November 2026. Open pull requests are listed in section 4 so that the roadmap does not propose what is already under review.

## 2. The papers

"[n]" in later sections means row n of this table. Venue "arXiv" means no venue was found on the page. "(abstract only)" means the note read no more than the abstract.

| # | Area | Short title | Authors | Year | Venue | Link | Relevance to MANA |
|---|---|---|---|---|---|---|---|
| 1 | Assistive | UNav efficacy study | Yang et al. | 2024 | Assistive Technology | https://par.nsf.gov/servlets/purl/10535999 | Best evaluation template: 20 BLV users, crossover, 9 metrics (idle time, wrong turns, cane contacts, help requests). Spoken turn-by-turn beat in-person directions on 8 of 9 metrics |
| 2 | Assistive | Virtual Whiskers | Feng et al. | 2024 | arXiv 2408.14550 (preprint) | https://arxiv.org/abs/2408.14550 | "Open path" guidance cut idle time and cane contacts in 10 blind users; a plain obstacle depth mode mostly did not |
| 3 | Assistive | All the Way There and Back | Tsai et al. | 2024 | arXiv 2401.08021 (preprint) | https://arxiv.org/abs/2401.08021 | Phone-in-pocket inertial wayfinding, 7 blind users. Speech timing and look-ahead wording caused missed turns. Backtracking aborted in 6 trials (unverified). Also a localisation reference |
| 4 | Assistive | PathFinder | Das et al. | 2025 | arXiv 2504.20976 (preprint) | https://arxiv.org/abs/2504.20976 | Monocular depth to "which way is open" on a phone. Direction accuracy under 40% on 30 images. Fails in low light and on stairs |
| 5 | Assistive | GuideTouch | Kozlov et al. | 2026 | HRI 2026 late-breaking (arXiv 2601.13813) | https://arxiv.org/abs/2601.13813 | Four-motor haptic patterns recognised about 93% of the time by 14 BLV users (preliminary); pattern recognition only, not avoidance |
| 6 | Assistive | Sensor-fusion framework for BVI | Silva, Wimalaratne | 2025 | arXiv 2501.15819 (preprint) | https://arxiv.org/abs/2501.15819 | Drop-offs were the worst class (67%) against 98% for front obstacles. Weak study (tiny, mixed sample, sonar) |
| 7 | Assistive | Trans4Trans | Zhang et al. | 2021 | arXiv 2108.09174 | https://arxiv.org/abs/2108.09174 | Glass needs its own segmentation head; 75.14% mIoU on Trans10K-v2. Older classic |
| 8 | Assistive | VLMs for navigation assistance | Li et al. | 2026 | arXiv 2603.15624 (preprint) | https://arxiv.org/abs/2603.15624 | VLM outputs inconsistent, hallucinated a wet-floor sign; authors judge none safe enough for high-stakes use |
| 9 | Assistive | Accessibility for Whom? | Li et al. | 2025 | CHI 2025 (arXiv 2502.19888) | https://arxiv.org/abs/2502.19888 | Barrier tolerance differs by device (N=190). Missing curb ramps passable for only 20 to 24% of wheelchair users. Image ratings, not measured thresholds |
| 10 | Assistive | What do BLV people want from smart devices? | Gamage et al. | 2023 | ASSETS 2023 (arXiv 2505.19325) | https://arxiv.org/abs/2505.19325 | 646-paper review plus 24 interviews; research focus barely matches user priorities (abstract only) |
| 11 | Assistive | Haptic feedback for BLV, review | Jiang et al. | 2024 | arXiv 2412.19105 (preprint) | https://arxiv.org/abs/2412.19105 | Haptic limits are hardware, function and weak evaluation methods (abstract only) |
| 12 | Assistive | Navigating the Last Mile | Varshney et al. | 2025 | arXiv 2504.19345 (preprint) | https://arxiv.org/abs/2504.19345 | Head camera is stable; cane camera sees near-ground; placement is a trade-off (abstract only) |
| 13 | Assistive | From White Canes to Edge AI | Zandi et al. | 2026 | arXiv 2611.00671 (preprint) | https://arxiv.org/abs/2611.00671 | 108-study survey: fragmented evaluation, few BLV participants, no standard benchmark (abstract only) |
| 14 | Assistive | Are large VLMs ready to guide BLV individuals? | Kim et al. | 2025 | arXiv 2510.00766 (preprint) | https://arxiv.org/abs/2510.00766 | Judge model trained on BLV preferences for guidance text; no numbers seen (abstract only) |
| 15 | Assistive | Contextually-relevant navigation instructions | Merchant et al. | 2024 | RO-MAN 2024 late-breaking (arXiv 2407.08219) | https://arxiv.org/abs/2407.08219 | Preferred instruction style varies by scenario; only 4 BLV users (abstract only) |
| 16 | Assistive | MR.NAVI | Pfitzer et al. | 2025 | arXiv 2506.05369 (preprint) | https://arxiv.org/abs/2506.05369 | Depth, RANSAC floor plane and clustering for obstacles; no numbers seen (abstract only) |
| 17 | Wheelchair / robots | CoNav Chair | Xu et al. | 2025 | arXiv 2507.11716 (preprint) | https://arxiv.org/abs/2507.11716 | 21-person study (21 healthy, unimpaired participants): shared control gave significantly fewer collisions than manual or autonomous, with no loss of speed. No numbers in the abstract |
| 18 | Wheelchair / robots | Socially-aware shared control | Xu et al. | 2024 | arXiv 2405.17279 (preprint) | https://arxiv.org/abs/2405.17279 | User preference field plus MPC with a control barrier function; qualitative results only |
| 19 | Wheelchair / robots | Shared control for a riding ballbot | Chen et al. | 2024 | arXiv 2409.07013 (preprint) | https://arxiv.org/abs/2409.07013 | Brake-only assistance plus haptic and audio cues; 20 users, fewer collisions, same speed |
| 20 | Wheelchair / robots | Robot Trajectron V2 | Song et al. | 2025 | arXiv 2509.19954 (preprint) | https://arxiv.org/abs/2509.19954 | Infers user intent with uncertainty; no real-robot test in the abstract |
| 21 | Wheelchair / robots | WeHelp | Abuduweili et al. | 2024 | arXiv 2409.12159 (preprint) | https://arxiv.org/abs/2409.12159 | Named modes (follow, teleop, remote help) switched by voice; no metrics, weakest evidence in the set |
| 22 | Wheelchair / robots | Autonomous powered wheelchair | Arreghini et al. | 2026 | arXiv 2607.06383 (preprint) | https://arxiv.org/abs/2607.06383 | Commercial chair plus RGB-D and lidar; feasibility demo with a list of open deployment problems |
| 23 | Wheelchair / robots | Tracked stair-climbing robot, bogie suspension | Pappalettera et al. | 2024 | Robotics (MDPI) 13(3):45 | https://www.mdpi.com/2218-6581/13/3/45 | Suspension keeps track contact on stair edges; multibody simulation only as far as confirmed |
| 24 | Wheelchair / robots | Autonomous step ascent, electric wheelchair | Botta, Bellincioni, Quaglia | 2022 | Mechatronics 86 | https://doi.org/10.1016/j.mechatronics.2022.102838 | Two lidars classify the obstacle; a climbing state machine acts on the class. Closest match to MANA's floor-to-stair step; older than the window; abstract only |
| 25 | Wheelchair / robots | Tracked-vehicle kinematics, power dissipation | Dixit, Burdick | 2020 | arXiv 2004.05176 | https://arxiv.org/abs/2004.05176 | Flat-ground kinematics mispredict motion on stairs; a stair model is better. Older classic |
| 26 | Wheelchair / robots | Capability-aware traversability | Capezzuto et al. | 2026 | IROS 2026 (accepted; arXiv 2607.20679) | https://arxiv.org/abs/2607.20679 | Traversability conditioned on the robot's own limits; AUROC +11.0% over the best baseline on executed trajectories. A search summary said a wheeled robot treats a stair drop as blocked (not verified) |
| 27 | Wheelchair / robots | V-STRONG | Jung et al. | 2024 | ICRA 2024 (arXiv 2312.16016) | https://arxiv.org/abs/2312.16016 | Self-supervised costmaps from human driving data plus MPC; off-road. Listed under two topics |
| 28 | Wheelchair / robots | Follow the Footprints | Jeon et al. | 2024 | ICRA 2024 | https://arxiv.org/abs/2402.15363 | The path the robot actually drove is the label, so the estimate is platform-specific |
| 29 | Wheelchair / robots | Wild Visual Navigation | Mattamala et al. | 2025 | Autonomous Robots 49:19 | https://arxiv.org/abs/2404.07110 | Online learning from a short demonstration; useful segmentation in under 5 min in the field; outdoor |
| 30 | Wheelchair / robots | BorealTC, proprioceptive terrain classification | LaRocque et al. | 2024 | IROS 2024 | https://arxiv.org/abs/2403.16877 | IMU, motor current and wheel odometry alone classify terrain; no accuracy numbers on the page |
| 31 | Wheelchair / robots | Learning mobile robot stability (IMUnet) | Rose et al. | 2025 | RSS 2025 workshop (poster) | https://arxiv.org/abs/2507.12731 | IMU and velocity network predicts a stability score without a terrain model; pilot only |
| 32 | Wheelchair / robots | ROS 2 maintainers' survey | Macenski et al. | 2023 | Robotics and Autonomous Systems | https://arxiv.org/abs/2307.15236 | Guide to Nav2 planners, controllers and costmap layers. A search summary said MPPI is preferred over TEB (not verified). Benchmarks disagree on which local controller is best (MPPI, DWB and Regulated Pure Pursuit each lead on some metrics), so #302 sweeps all three on our campus |
| 33 | Wheelchair / robots | Robotino Nav2 stack | Borse et al. | 2024 | RoboCup 2024 (Springer) | https://arxiv.org/abs/2411.09441 | Nav2 in simulation against three real robots; performance close. A template for a sim-to-real table |
| 34 | Wheelchair / robots | Energy-efficient costmap tuning | Albonico et al. | 2026 | ICRA 2026 | https://arxiv.org/abs/2609.12971 | Best costmap settings depend on the environment; some settings clearly cost energy and performance |
| 35 | Wheelchair / robots | Chance-constrained MPPI (DUCCT-MPPI) | Serfling et al. | 2026 | arXiv 2605.28330 (preprint, IROS submission) | https://arxiv.org/abs/2605.28330 | About 28% higher success in dense scenes, simulation only. A claimed Nav2 comparison is unverified. Useful idea is the calibration check |
| 36 | Perception | Depth Anything V2 | Yang et al. | 2024 | NeurIPS 2024 | https://arxiv.org/abs/2406.09414 | Our current depth backbone; no uncertainty output; glass and gloss not fixed. Licence: the small model is Apache-2.0; the base and large models are CC-BY-NC (non-commercial) |
| 37 | Perception | Metric3Dv2 | Hu et al. | 2024 | TPAMI | https://arxiv.org/abs/2404.15506 | Metric depth plus surface normals; normals give a scale-free step cue. Licence: verify |
| 38 | Perception | UniDepth | Piccinelli et al. | 2024 | arXiv (no venue on page) | https://arxiv.org/abs/2403.18913 | Predicts camera intrinsics itself; useful for varied phone frames. Licence: verify |
| 39 | Perception | Depth Pro | Bochkovskii et al. | 2025 | ICLR 2025 | https://arxiv.org/abs/2410.02073 | Sharp metric depth plus focal length, 0.3 s for 2.25 MP; too slow per frame |
| 40 | Perception | MoGe-2 | Wang et al. | 2025 | NeurIPS 2025 | https://arxiv.org/abs/2507.02546 | Metric point map in one pass; a later search result said it can underestimate scale on in-the-wild photos (not read) |
| 41 | Perception | Depth Anything 3 | ByteDance Seed | 2026 | ICLR 2026 | https://arxiv.org/abs/2511.10647 | Successor to DA2; the authors claim better monocular depth; licence not checked |
| 42 | Perception | Video Depth Anything | Chen et al. | 2025 | arXiv | https://arxiv.org/abs/2501.12375 | Temporally stable depth; smallest model said to run at 30 FPS |
| 43 | Perception | Booster | Zama Ramirez et al. | 2024 | TPAMI | https://arxiv.org/abs/2301.08245 | Benchmark for depth on specular and transparent surfaces; a ready test for glossy floors |
| 44 | Perception | Depth for transparent and mirror surfaces | Costanzino et al. | 2023 | ICCV 2023 | https://arxiv.org/abs/2307.15052 | Label-free: inpaint glass, predict depth, use it as a pseudo-label to fine-tune |
| 45 | Perception | Robust depth in non-Lambertian surfaces | Zhang et al. | 2024 | ECCV Workshop TRICKY | https://arxiv.org/abs/2408.06083 | Fine-tunes DA2: +33.39% on Booster zero-shot. Closest to our glossy-floor failure; weights release not confirmed |
| 46 | Perception | TransCues | Vu et al. | 2026 | WACV 2026 | https://arxiv.org/abs/2512.07034 | Boundary and reflection modules; +4 to +13 mIoU on glass and mirror sets; latency not given |
| 47 | Perception | Glass segmentation with RGB-D (WFF) | Lin et al. | 2025 | CVIDL 2025 | https://arxiv.org/abs/2508.01639 | RGB-D fusion plug-in; MJU-Glass collected by a navigating robot |
| 48 | Perception | Foundation models and curb segmentation | Sheng et al. | 2024 | arXiv | https://arxiv.org/abs/2406.07202 | Zero-shot foundation models give up to 95% false positives on curbs; dataset availability not confirmed |
| 49 | Perception | RGB-D stair detection | Wang et al. | 2022 | arXiv 2212.01098 | https://arxiv.org/abs/2212.01098 | Learned RGB or depth selector plus line clustering; stair edges are clearer in depth when descending. Older but on topic |
| 50 | Perception | Onboard staircase modelling from point clouds | Qing et al. | 2024 | arXiv 2405.01918 | https://arxiv.org/abs/2405.01918 | Boundary-aware loss and tilt correction; no numbers; dataset availability unconfirmed |
| 51 | Perception | AMFNet, drivable road and negative obstacles | Feng et al. | 2023 | IEEE IV 2023 | https://arxiv.org/abs/2304.13979 | Masks out untrustworthy depth in fusion; negative-obstacle dataset |
| 52 | Perception | Real-time freespace segmentation for drop-offs | Singhani | 2019 | arXiv 1902.00842 | https://arxiv.org/abs/1902.00842 | Single-camera freespace net that treats drop-offs as non-free (about 55 fps). Older classic |
| 53 | Perception | YOLOE | Wang et al. | 2025 | ICCV 2025 | https://arxiv.org/abs/2503.07465 | The detector we run; text, visual-prompt and prompt-free modes. Licence probably AGPL: verify |
| 54 | Perception | YOLO-World | Cheng et al. | 2024 | CVPR 2024 | https://arxiv.org/abs/2401.17270 | Older open-vocabulary detector; baseline only. Licence reported as GPL-v3: verify |
| 55 | Perception | Grounding DINO | Liu et al. | 2024 | arXiv 2303.05499 (v5) | https://arxiv.org/abs/2303.05499 | Strong open-set labeller; offline auto-labelling only |
| 56 | Perception | SAM 2 | Ravi et al. | 2024 | arXiv 2408.00714 | https://arxiv.org/abs/2408.00714 | Video mask propagation for cheap labels |
| 57 | Perception | EdgeTAM (and EfficientTAM) | Zhou et al. | 2025 | CVPR 2025 | https://arxiv.org/abs/2501.07256 | SAM 2 at 16 FPS on a phone; for keeping a hazard alive across frames |
| 58 | Perception | Uncertainty and foundation models in monocular depth | Landgraf et al. | 2025 | ISPRS Open J. (arXiv 2501.08188) | https://arxiv.org/abs/2501.08188 | Five uncertainty methods on DA2; Gaussian NLL fine-tuning is the best value |
| 59 | Perception | UfM*, uncertainty from motion | Sudhakar et al. | 2026 | arXiv 2605.23098 (preprint) | https://arxiv.org/abs/2605.23098 | Uncertainty from frame-to-frame disagreement, one inference per frame; code not confirmed |
| 60 | Localisation | KISS-ICP | Vizzo et al. | 2023 | IEEE RA-L | https://arxiv.org/abs/2209.15397 | Lidar-only odometry with few parameters; a cheap second odometry (abstract only) |
| 61 | Localisation | KISS-SLAM | Guadagnino et al. | 2025 | IROS 2025 | https://arxiv.org/abs/2503.12660 | KISS-ICP plus loop closure; read from a search summary only |
| 62 | Localisation | GLIM | Koide et al. | 2024 | Robotics and Autonomous Systems (arXiv 2407.10344) | https://arxiv.org/abs/2407.10344 | Survives degenerate corridors: ATE 0.017 to 0.389 m against 0.297 to 15.551 m for FAST-LIO2 on 8 sequences; needs a GPU |
| 63 | Localisation | FAST-LIO2 | Xu et al. | 2022 | IEEE T-RO | https://arxiv.org/abs/2107.06829 | Baseline lidar-inertial odometry, up to 100 Hz (abstract only). Older classic |
| 64 | Localisation | SuperLoc | Zhao, Zhu et al. | 2024 | arXiv 2412.02901 (preprint) | https://arxiv.org/abs/2412.02901 | Predicts localisability from scan geometry before optimising; the abstract states a 54 percent accuracy gain; outlier rates of 8.03% against 58.49% on one multi-floor set are unverified |
| 65 | Localisation | RELEAD | Chen et al. | 2024 | arXiv 2402.18934 (preprint) | https://arxiv.org/abs/2402.18934 | Hessian-based degeneracy detection plus robust fusion with GNSS and other odometry; not best on every sequence |
| 66 | Localisation | Selective Kalman Filter | Xu et al. | 2024 | arXiv 2412.17235 (preprint) | https://arxiv.org/abs/2412.17235 | Fuse a second sensor only in the degenerate directions (abstract only; qualitative) |
| 67 | Localisation | Indoor localisation for visually impaired travellers with a smartphone | Fusco, Coughlan | 2020 | W4A 2020 | https://doi.org/10.1145/3371300.3383345 | Phone VIO plus floor-plan particle filter; about 1 m median error with 6 blind users; older |
| 68 | Localisation | Multi-floor pedestrian dead reckoning, Viterbi floor detection | De Cock et al. | 2021 | Sensors | https://doi.org/10.3390/s21134565 | Viterbi over accelerometer, barometer and Wi-Fi: 99.1% floor accuracy real-time with 2 APs per floor. Older but on topic |
| 69 | Localisation | Vertical positioning in multi-building environments | Marjasz et al. | 2024 | Scientific Reports | https://doi.org/10.1038/s41598-024-64824-9 | GPS satellite SNR percentile gives building entry; barometer counts floors; lifts are the weak point (about 75% sensitivity) |
| 70 | Localisation | DeepIOD | Dastagir et al. | 2024 | Sensors | https://doi.org/10.3390/s24165125 | Vote over IMU, light and GPS accuracy for indoor or outdoor; IMU alone reached only about 76 to 78% on unseen data |
| 71 | Localisation | Integrity-constrained factor graph for GNSS | Xia, Wen, Hsu et al. | 2024 | NAVIGATION (ION) | https://doi.org/10.33012/navi.660 | Switch variables down-weight bad satellites; a protection level bounds error (summary-level read) |
| 72 | Localisation | Dilution effect in multi-link wireless sensing | Khamaisi, Rodrigues | 2026 | arXiv 2602.10823 (preprint) | https://arxiv.org/abs/2602.10823 | One well-placed ESP32 link beat 72 fused links; placement mattered more than classifier (abstract only) |
| 73 | Localisation | Conformal prediction for indoor positioning | Zhou et al. | 2025 | arXiv 2505.01810 (preprint) | https://arxiv.org/abs/2505.01810 | Prediction sets with a coverage level; a trust signal (abstract only) |
| 74 | Localisation | HYMN indoor positioning benchmark | Schwarzbach, Ammad | 2026 | arXiv 2609.25835 (preprint) | https://arxiv.org/abs/2609.25835 | A Bayesian grid filter matches deep learning on median error; deep models degrade on held-out places (abstract only) |
| 75 | Localisation | SceneVGGT | Gelencser-Horvath et al. | 2026 | arXiv 2602.15899 (preprint) | https://arxiv.org/abs/2602.15899 | Online semantic 3D SLAM projected to a floor plan; heavy GPU, so lab-side only (abstract only) |
| 76 | Decision / safety | Formalizing stateful behaviour trees | Serbinowska et al. | 2024 | FMAS 2024 / EPTCS 411 | https://arxiv.org/abs/2411.14165 | Behaviour trees with a blackboard can be model-checked (nuXmv via BehaVerify) |
| 77 | Decision / safety | Behaviour trees with contingency monitors | Serbinowska et al. | 2024 | FMAS 2024 / EPTCS 411 | https://arxiv.org/abs/2411.14162 | Runtime monitors that correct a tree, verified together with it; no numbers in the abstract |
| 78 | Decision / safety | Behaviour trees and state machines in robotics | Ghzouli et al. | 2023 | IEEE TSE 49(9) | https://arxiv.org/abs/2208.04211 | Empirical basis for a behaviour tree plus a state machine |
| 79 | Decision / safety | The Safety Filter | Hsu et al. | 2023 | Annu. Rev. Control Robot. Auton. Syst. | https://arxiv.org/abs/2309.05837 | Safety filter = monitor, minimal intervention, fallback; conceptual |
| 80 | Decision / safety | Safe planning with conformal prediction | Lindemann et al. | 2023 | RA-L (per search snippet) | https://arxiv.org/abs/2210.10254 | Conformal regions around predicted pedestrians give a stated-probability guarantee; CARLA only |
| 81 | Decision / safety | Conformal predictive safety filter | Strawn et al. | 2023 | RA-L | https://arxiv.org/abs/2306.02551 | Wrap any controller in a filter that stays close to its action; simulation |
| 82 | Decision / safety | Interaction-aware conformal prediction for crowds | Huang et al. | 2024 | WAFR 2024 (arXiv 2502.06221) | https://arxiv.org/abs/2502.06221 | Error margin depends on the robot's own planned motion |
| 83 | Decision / safety | Generalizable crowd-navigation safety, conformal | Yao et al. | 2025 | arXiv 2508.05634 (preprint) | https://arxiv.org/abs/2508.05634 | Online adaptive conformal margins; 96.93% success against 5.92 to 13.81% collisions for baselines (unverified; abstract gives over 3.72x fewer collisions and over 8.80 percent higher success); real robot, no fine-tuning |
| 84 | Decision / safety | CoCoNav | Guo et al. | 2026 | arXiv 2608.07751 (preprint) | https://arxiv.org/abs/2608.07751 | Propose with a soft plan, then verify against calibrated bounds and a contingency; unreviewed |
| 85 | Decision / safety | Fallback-safe MPC with runtime monitors | Sinha et al. | 2023 | IEEE CDC 2023 | https://arxiv.org/abs/2309.08603 | Calibrated perception monitor plus a fallback plan that needs no perception |
| 86 | Decision / safety | Shielding under perception errors | Scarbro et al. | 2025 | RV 2025 | https://arxiv.org/abs/2506.17275 | Allow an action only if safe for every state in a conformal set |
| 87 | Decision / safety | Evidential grid-map fusion self-assessment | Schumann et al. | 2024 | ITSC 2024 (per DOI) | https://arxiv.org/abs/2409.20286 | Sensor conflict becomes a degradation score fed to the planner |
| 88 | Decision / safety | Robust CBFs, online adaptation | Das et al. | 2025 | RA-L (per DOI; arXiv 2508.19159) | https://arxiv.org/abs/2508.19159 | Adapt the safety margin online from estimate uncertainty; tracked vehicle |
| 89 | Decision / safety | Point-cloud CBFs for MPC | Liang et al. | 2025 | IROS 2025 | https://arxiv.org/abs/2510.02885 | Predicted moving points become barrier constraints in an MPC; code released |
| 90 | Decision / safety | Evaluating social robot navigation | Francis et al. | 2023 | arXiv 2306.16740 (v4, position paper) | https://arxiv.org/abs/2306.16740 | Eight principles and a metric framework; keep safety and comfort metrics apart |
| 91 | Decision / safety | Social navigation benchmarking, review | Chhetri et al. | 2025 | arXiv 2510.22448 (preprint) | https://arxiv.org/abs/2510.22448 | 85 papers reviewed; no standard benchmark |
| 92 | Decision / safety | Data-driven social navigation metrics | Bachiller-Burgos et al. | 2025 | ICSR 2026 (arXiv 2509.01251) | https://arxiv.org/abs/2509.01251 | Learned rating from 4,402 human-rated trajectories |
| 93 | Decision / safety | The Reality Gap in Robotics | Aljalbout et al. | 2025 | Annu. Rev. Control Robot. Auton. Syst. 2026 (arXiv 2510.20808) | https://arxiv.org/abs/2510.20808 | Survey of sim-to-real gap causes and metrics |

Seen in search results but not read, so not in the table: a 2025 MDPI wheelchair stair-recognition paper, a Brawijaya descending-stairs wheelchair classifier, a 2024 paper on autonomous-wheelchair road crossing in rain and fog (arXiv 2406.18557), Arena-Bench, ARAware, and two evidential-fusion papers.

Two gaps came up across the notes. First, no 2023 to 2026 peer-reviewed paper was found that reports stairs-down or drop-off detection with blind or wheelchair users together with false-alarm rates, and none on drop or stairs-down detection from phone RGB alone. Second, no recent paper on MPC for tracked or wheel-track robots on stairs, and none combining Nav2, Gazebo-to-hardware transfer and a wheelchair with numbers. Both are reasons to be modest about what MANA can claim.

## 3. The ideal navigation system for MANA

This is the target drawn from the papers, layer by layer. Each element has three parts: what the papers report, where MANA is today, and the gap. "Today" comes from `docs/results.md` and `decision.py` on main. Noise in the scripted world is assumed, not measured, and nothing has run on a real chair.

### 3.1 Perception

**Multi-cue confirmation of drops and stairs.**
- Papers report: drop-offs are the weakest class in a small user study, 67% against 98% for front obstacles [6]. Stairs-down edges are fuzzy in RGB but clear in depth [49]. A "confident floor" framing (alarm when the ground ahead is not confidently floor) suits drops and gloss alike [52]. A RANSAC floor plane is a standard geometric check [16]. A lidar-based chair step detector classifies, then acts through a state machine [24].
- MANA today: the core needs two independent ground sources to change mode, and stops on one source for a drop. A lone step stops. Stairs down ask first, then go on tracks after a yes (branch order in `decision.py`). Gazebo: down a 12-riser flight after a yes, but only with a test oracle as the second sensor. On real phone frames the detector found 6 of 12 stair frames with 0 false alarms on 16 level and ramp frames (#131). The stairs segmenter scores about 0.34 IoU on held-out SANPO walks, and depth adds about 3 points there, which is less than the spread between runs.
- Gap: a real second ground sensor on the chair (#262 is in review), a geometric floor-plane check, and a "forward floor unverified, so slow and ask" rule.

**Temporal depth.**
- Papers report: frame-to-frame flicker is a likely source of false drops, and video-consistent depth exists [42]. Disagreement between frames can serve as an uncertainty signal at one inference per frame [59].
- MANA today: per-frame Depth Anything V2. PR #276 holds a drop for 3 images and adds a glare mask. The phone depth ground reading is off by default because it took level floors for drops (#131).
- Gap: a depth model or warp check that is consistent over time, tested for false drops per minute.

**Uncertainty heads.**
- Papers report: a Gaussian-NLL fine-tune gives usable depth uncertainty at close to baseline cost [58]. Fusion that masks untrustworthy depth beats naive RGB-D fusion [51].
- MANA today: detector confidence is measured. On SANPO test frames it is under-confident from 0.3 to 0.8 (expected calibration error 0.071). Depth has no uncertainty output.
- Gap: a per-pixel trust mask and a depth variance, so "drop and confident" can be separated from "drop".

**Glass and glossy floors.**
- Papers report: glass needs its own head [7]. A stronger glass model gains 4 to 13 mIoU [46]. Glossy and transparent surfaces have a benchmark [43] and two fine-tuning recipes [44, 45].
- MANA today: a pretrained pixel-wise glass model scores IoU 0.655 to 0.668 on GSD-S, finds glass ahead in 87 to 89% of photos that have it, and is false on 5 to 12 of 943 photos without glass. A 3-frame rule trims home-frame false alarms. A glass door or wall message is in review (#280). Real glass on the route is not yet checked.
- Gap: the route check, and a Booster-style measure for gloss.

### 3.2 Localisation

**Lidar odometry with degeneracy flags and an independent second odometry.**
- Papers report: lidar-inertial systems can drift badly in degenerate corridors, while GLIM stays at 0.017 to 0.389 m on the same sequences [62]. A per-scan localisability score predicts trouble before the optimiser runs [64]. Detected degenerate directions can be handed to another sensor only in those directions [65, 66]. KISS-ICP is a low-tuning second odometry [60].
- MANA today: slam_toolbox on a saved map. Indoors in Gazebo the map pose has mean error 0.19 to 0.23 m, 95th percentile 0.93 to 1.20 m, and jumped 0.95 to 1.27 m along a bare corridor in all three runs. A jump gate removes jumps before the EKF (#43). `docs/decisions.md` records why slam_toolbox was chosen over KISS-ICP and FAST-LIO2. A 3D lidar option is in review (#275).
- Gap: a flag that fires before the jump, and an agreement check against a second odometry.

**Floor HMM.**
- Papers report: a Viterbi floor detector over barometer, accelerometer and Wi-Fi reached 99.1% floor accuracy [68]. Barometer floor counting reached about 95% sensitivity and 97.5 to 98% specificity, with lifts the weak point [69].
- MANA today: a barometric floor HMM is in review (#290). The phone sends no pressure yet, so it cannot run on real walks.
- Gap: real phone walks with known floor changes to test it.

**GPS integrity.**
- Papers report: satellite SNR percentile, accuracy and light together beat one cue [69, 70]. A protection-level style bound is better than a bare fix [71].
- MANA today: GPS to lidar map within 1.4 to 1.6 s of each of 16 outages, 12 of 13 runs pass, and one unexplained flap in 26 outages (#42). A GPS trust score with hysteresis is in review (#289).
- Gap: the trust score tested under multipath bias and drift, not only dropout.

### 3.3 Decision

**Behaviour tree plus independent monitor.**
- Papers report: a safety filter is a monitor, a minimal intervention and a fallback [79]. Behaviour trees with contingency monitors can be verified together [77]. Behaviour trees with state machines is a common design [78].
- MANA today: a py_trees selector with a fixed priority order (user stop, drop, obstacle, lone step, stairs down question, going down, manual, step, slip, hold tracks, no ground, slow, someone near, waiting, no depth, no alert link, no position, wheels). A stop holds 0.5 s. Mutation testing kills 84.4% of 347 mutants in `decision.py`. 6,800 scripted noisy runs with zero mishaps, under assumed noise. An independent output monitor is in review (#292).
- Gap: the monitor in a pull request, and model checking of the priority order [76].

**Stopping-distance cap.**
- Papers report: propose a speed, then allow it only if a stop fits [84, 81]. Barrier-style constraints give a smooth slow-down [89, 88].
- MANA today: at 0.5 m/s² deceleration a person stepping out 1.2 m ahead is reached (-0.48 m left); from 1.5 m/s² the chair keeps 0.35 m or more (#84); this stopping-distance table is at a 0.2 s reaction time. The real chair's deceleration is not measured. A stopping-distance speed cap is in review (#293). A tip-over margin is in review (#282), and an MPC speed tracker is in review (#281).
- Gap: the cap merged and tested against the late-obstacle case.

**Calibrated and conformal margins.**
- Papers report: conformal quantile margins around a predicted distance, updated online [80, 83]. Decide on the worst case in a calibrated set [86]. Margins may depend on the robot's own speed [82].
- MANA today: margins are hand-set (`Limits`: edge 0.5 m, obstacle stop 0.8 m, slow 2.0 m, min trust 0.5). "Moving towards counts nearer" is a hand factor.
- Gap: replace hand factors with a quantile from logged tracks.

**Trust and conflict handling.**
- Papers report: calibrate trust against logged error and keep a fallback that needs no perception [85]. Treat sensor disagreement as information [87].
- MANA today: reports under 0.5 trust or older than 0.5 s are ignored. Calibration measured for the detector only (#87); the results note that lowering the threshold is a separate decision. Disagreement either confirms a step or does not. There is no conflict score.
- Gap: a conflict score that drops the device to slow, and trust set from logged error per sensor.

**Per-device profiles.**
- Papers report: barrier tolerance depends on the device [9]. Traversability depends on the robot's own limits [26, 28].
- MANA today: `Mount` holds geometry and speed. Some thresholds are per place (the phone adds a 2.1 m walker reach to drops). Mode (wheels or tracks) changes the decision. Curb, slope and gap limits are one set.
- Gap: a profile per device (cane, walker, chair on wheels, chair on tracks).

**Proprioceptive vote and tip-over backstop.**
- Papers report: IMU, motor current and odometry classify terrain [30]. IMU alone predicts a stability score [31]. Tracks on stairs need their own motion model [25].
- MANA today: tilt and wheel slip are inputs. A geometric tip-over margin is in review (#282). IMU-lost handling is in review (#284).
- Gap: a learned or rule-based third vote and a rate-aware IMU limit, validated on hardware.

### 3.4 Interaction

**Open-path guidance as the main output.**
- Papers report: "which way is open" cut idle time and cane contacts in 10 blind users [2]. Monocular open-path direction is weak, under 40% right [4]. Several simultaneous cues confuse users [6].
- MANA today: three corridors from the 3D camera are said by the core (merged, #254). Route scoring of which way is open and door signs is in review (#266).
- Gap: a Virtual-Whiskers-style obstacle-field test and a stated message rate.

**Short, early messages.**
- Papers report: advance notices were passed by fast walkers, and chained look-ahead phrases caused wrong turns [3]. Style preference varies, from 4 users [15].
- MANA today: one message at a time. The phone allows a 2.1 m reach for a walker to hear and stop. That figure is our own estimate from walking-speed and reaction-time sources, not measured.
- Gap: log message length against time-to-hazard on real walks.

**VLMs kept out of stop, slow and go.**
- Papers report: VLMs hallucinate and vary between runs [8], and no VLM was judged safe enough for high-stakes use. Judge models for guidance text exist [14].
- MANA today: no VLM in the decision path. Spoken questions are answered from the core's state (#270, in review).
- Gap: none to close; keep the rule, and test any future description feature by repeating each query 10 times.

### 3.5 Evaluation

**Scenario set across scripted, Gazebo and device.**
- Papers report: sim and real can be reported side by side [33, 93]. A shared metric framework exists [90, 91].
- MANA today: scripted 200 runs per scenario with the baseline; Gazebo pass marks (all but one of the current marks pass, the miss being a message, #171); a route check in review (#283); a hardware-in-the-loop plan in review (#287, #288).
- Gap: a per-stage decision agreement table.

**Safety against comfort metrics, and confidence bounds.**
- Papers report: keep collisions, minimum distance and time to collision apart from unneeded stops and flicker [90].
- MANA today: marks are pass or fail per scenario. Zero mishaps in 6,800 runs gives a rough 95% upper bound of about 4.4 per 10,000 runs, inside the assumed noise only. It is not proof of safety.
- Gap: per-hazard recall and false alerts, plus a comfort block.

**User-study protocol.**
- Papers report: UNav's crossover with nine metrics [1]; a three-arm shared-control comparison [17]; a Virtual-Whiskers obstacle field with occluder glasses [2]. Most BLV studies have 4 to 20 participants [13].
- MANA today: none. No users have tried it.
- Gap: a pilot with sighted people in occluders, then BLV users with ethics approval.

## 4. Ranked roadmap

Ranked by safety benefit over effort. Effort: S is days, M is about a week or two, L is weeks or more. "No hardware" means it can be done in the scripted world, Gazebo, recorded video or the lab GPU. Status is as of 29 November 2026. Open pull requests relevant to this list: #254 merged; in review #256 edge memory on foot, #288 hardware-in-the-loop stage 1, #289 GPS trust score, #290 barometric floor HMM, #291 15 degree slope fix, #292 independent output monitor, #293 stopping-distance speed cap, #262 chair-camera stairs segmentation, #265 curb segmentation (negative result), #266 route scoring, #269 mobility states, #270 spoken questions, #271 health rules, #272 stair geometry, #273 and #281 MPC, #275 3D lidar, #276 phone depth fixes, #279 and #284 track holds, #280 glass door or wall, #282 tip-over margin, #283 route check, #286 to #288 specification and hardware-in-the-loop, #295 depth checked over time, #296 stairs depth channel and auto-labels, #297 calibrated distance margin, trust and conflict score, #298 second odometry, lidar degeneracy flag and the three-arm assistance study, #299 Gazebo ground-truth logger, #300 glossy-floor and glass depth fine-tune, #301 per-device profiles, #302 Nav2 tuning sweep, #303 decision-tree priority invariants, #304 manual mode waits for the ground sensors, #305 evaluation pack, #306 phone second cue for drops, #307 proprioceptive third vote. Licence note: the Depth Anything V2 base and large models are CC-BY-NC (non-commercial), so where this list recommends Depth Anything V2 (or a fine-tune of it) only the small model is Apache-2.0.

| Rank | Item | Benefit (papers report) | Effort | Depends on | Test that would show it worked | Status | No hardware? |
|---|---|---|---|---|---|---|---|
| 1 | Independent output monitor: a separate check that forces stop when a fresh trusted pair puts an obstacle inside stopping distance | Catches a tree bug that no sensor fault would [77, 79] | S | none | Inject 20 or more faults (swap a priority, drop the 0.5 s hold, change 0.5 trust); every one must be caught by tests or the monitor | In review, PR #292 | Yes |
| 2 | Stopping-distance speed cap: a speed is allowed only if a stop from it fits | Closes the late-obstacle case; the filter only reduces speed [81, 84] | S to M | Real chair deceleration for final numbers | Gazebo sweep of speed and distance with crossing pedestrians. Late obstacle at 0.5 m/s² must leave more than 0 m (today -0.48 m). Count extra slowing against the current rule | In review, PR #293 | Yes for logic; the deceleration needs hardware |
| 3 | Fewer false drops from phone depth: 3-image hold, 15 degree slope fix, then temporal depth (small video model or warp check) and a gloss fine-tune | Flicker and gloss are the known false-drop sources [42, 45, 59] | S, then M | Lab GPU, own route recordings | False drops per minute on the glossy corridor walk before and after; recall on the same stairs and curb clips must not fall. A 15 degree ramp read as ramp in the route check (#283) | 3-image hold in PR #276; 15 degree fix in PR #291; depth checked over time in PR #295; phone second cue in PR #306; glossy-floor depth fine-tune in PR #300 (lab script ready, numbers pending; the checkpoint is non-commercial, from Booster and GSD-S) | Yes |
| 4 | Two-cue confirmation and "ask if forward floor is unverified": a real second ground sensor on the chair, a floor-plane check, slow-and-ask on one cue | Drop-offs are the weakest class; a second cue is the usual fix [6, 16, 49, 52] | M | Lab GPU | Gazebo hidden drops of several heights: falls with and without the rule, and the extra stops it costs. Glossy-floor replay for false drops. Stairs-down recall as a no-regression gate | Partly in PRs #262, #272 and #306 (phone second cue); the floor-plane check not started | Yes |
| 5 | Barometric floor HMM | One false stairs event cannot change the floor [68, 69] | S | Phone walks with known floor changes | Floor accuracy over whole walks; missed and false changes against about 95% and about 98% in [69]; a door slam must not change the floor | In review, PR #290; the phone sends no pressure yet | Needs the phone and a real building, not robot hardware |
| 6 | GPS trust score with hysteresis | Replaces a fixed timer with a score [69, 70, 71] | S to M | Gazebo faults; phone at building entrances | Injected multipath bias, drift and dropout: switch latency (today 1.4 to 1.6 s), false switches, and no flap across at least 26 outages | In review, PR #289 | Yes for Gazebo |
| 7 | Calibrated distance margin (conformal), updated online | Gives the margin a stated miss rate [80, 83, 86] | M | Logged phone and Gazebo tracks | Hold out a third of the tracks; coverage within about 2 points of target; replay the scripted runs and report stops, unneeded stops and stop distance | In review, PR #297 | Yes with Gazebo pedestrians; real walks later |
| 8 | Calibrated trust, conflict score and fallback | "Trust above 0.5" gets a known failure rate [85, 87] | M | Logged errors per sensor | Reliability diagram per sensor; single-sensor faults (stuck, biased, late, contradicting) with no unsafe go in the scripted world and Gazebo | In review, PR #297 (detector calibration exists, #87) | Yes |
| 9 | Evaluation pack: per-hazard recall and false alerts, safety and comfort metrics apart, confidence bounds, per-stage decision agreement | The field has no common benchmark [13, 90, 91, 93] | S to M | Route recordings | One report from a frozen tree over the scripted, Gazebo and recorded-video stages; each disagreement traced to a sensor-error cause | Partly in PRs #266, #283 and #305 (evaluation pack with 95% bounds); Gazebo ground-truth logger in PR #299; a three-arm assisted-driving study in Gazebo (manual, MANA-assisted, autopilot) in PR #298 (lab script ready, numbers pending) | Yes |
| 10 | Device profiles: curb, slope and gap limits per device | A curb is go for a cane and stop for a chair [9, 26] | S to M | Tip-over margin (#282) | Gazebo curb and ramp cases per profile, go or stop correct in every case | In review, PR #301 | Yes |
| 11 | Predictive lidar localisability flag and a second odometry (KISS-ICP) | Warns before a jump; flags disagreement [60, 62, 64] | M | 3D lidar (#275); lab GPU for a GLIM reference | Long featureless corridor with injected slip: time to flag, false alarms on clean runs, how often it fires before the jump gate | In review, PR #298 (KISS-ICP second odometry with a lidar degeneracy flag; lab script ready, numbers pending) | Yes |
| 12 | Model-check the behaviour tree (BehaVerify and nuXmv) | "All reachable states checked" instead of sampled runs [76] | M | Check support for our py_trees version (unverified) | Priority, staleness, trust and hold properties pass; every injected mutant is caught by the checker or the monitor | Not started for BehaVerify and nuXmv; PR #303 checks the priority invariants over an abstract input space (a different, lighter check) | Yes |
| 13 | Stairs-down with a depth channel and gravity-corrected geometry | Stairs-down cue is in depth [49, 50] | M | Lab GPU; Mendeley RGB-D stairs | Held-out walk IoU against about 0.34 today, and stairs-down recall on its own; chair-camera simulation as the upper bound | Geometry in PR #272; RGB-D stairs training and Grounding DINO and SAM 2 auto-labels in PR #296 (lab script ready, numbers pending; auto-labels are not trained on before a person scores a sample) | Yes |
| 14 | Proprioceptive third vote and IMU tip-over backstop | Works when the camera is blocked [30, 31] | M | Hardware to validate slip and friction | Camera dropout and ghost steps in Gazebo: false and missed steps against ground truth; 150 kg offset payload on a 15 degree slope with no tip-over | Proprioceptive third vote in PR #307; tip-over margin in PR #282 | Gazebo yes; slip needs hardware |
| 15 | Message timing and open-path obstacle-field test | Idle time falls with open-path cues [2, 3] | S | Real walks | Easy, medium and hard obstacle fields: idle time, stops, message length against time-to-hazard | Scoring in PR #266; timing not started | Needs real walks |
| 16 | User study: sighted-with-occluder pilot, then BLV crossover | The only way to show the layer helps people [1, 17] | L | Ethics approval, participants, a device or phone | UNav-style metrics on the same routes with and without MANA; report false alerts and per-hazard recall | Not started | No |

## 5. What not to adopt now

- **A VLM in the safety path [8].** Outputs vary between runs and hallucinate. Keep any VLM for description, and test each query 10 times.
- **Learned traversability networks [26, 27, 29].** Outdoor or off-road, data hungry, and a rule-based mode-aware costmap does the job we need. The footprint idea [28] can start as plain logging of past traversals.
- **Intent inference [20] and voice or remote modes [21].** Little gain at this stage. Our mobility state machine (#269) already names modes.
- **The DUCCT-MPPI planner [35] and a custom planner.** Simulation only and unreviewed. Keep Nav2 defaults [32] and take only the idea of checking calibration.
- **Full control barrier function MPC [18, 88, 89].** Our MPC only controls speed, so one distance constraint is enough. Revisit if the MPC grows.
- **Heavy models on the phone or chair [39, 41, 75].** Depth Pro is about 3 fps and VGGT-style SLAM needs a large GPU. Use them as lab-side teachers or references.
- **Zero-shot foundation curb segmentation [48].** Up to 95% false positives. Our own curb segmentation already ended with a negative result (#265).
- **A learned Wi-Fi positioning model [74].** Deep models degrade on held-out places. If Wi-Fi sensing grows, use a grid filter and evaluate on held-out places [73, 74].
- **More ESP32 boards without a placement test [72].** One well-placed link beat 72 fused links in one preprint.
- **Thresholds from survey ratings [9].** The ratings are of images, not measured dimensions. Use them to justify a profile, not its numbers.
- **A learned human-judgement metric [92].** Overkill. Rate about 100 stops by hand instead.
- **Safe reinforcement learning, and the RL parts of [83].** Not practical for a decision layer that must be explainable. Take only the online margin update.
