# Sources of the mobility-aid agent types and the adult's speeds

One row per type and parameter. Types that share a value share a row. **Status:**
- *measured*: the value is taken from the study;
- *derived*: computed from a measured value, the calculation is given;
- *estimate*: no study found, so the value is our own. "Inherited" means the type keeps the value of the type it extends.
- *assumption*: a modelling choice rather than a number, stated with its reasoning so a paper can state it too.

The `yaml` field is where the value lives in the agent-type file.

| Type | Parameter (`yaml` field) | Value | Unit | Source | Who was measured | Status |
|---|---|---|---|---|---|---|
| adult, and every type that extends it without its own speeds | comfortable speed (`desired_velocity`) | 1.3 ± 0.18, clipped to 0.7–1.9 | m/s | [Ottawa 2022] solo walks at a leisurely pace: 1.32 ± 0.18 m/s, range 0.75–1.87 (302 walks). Each walk's median speed over the 2.5 m before the door, from the trajectories (central difference over 0.4 s). The files do not name the pace; their mean speeds fall into two clusters, 1.22–1.44 and 1.71–1.79 m/s, taken as leisurely and urgent | adults of the Ottawa 2022 bottleneck experiment, each walking alone | measured |
| adult, and every type that extends it without its own speeds | maximum speed (`max_velocity`) | 1.75 ± 0.21, clipped to 1.3–2.4 | m/s | [Ottawa 2022] the same solo walks at an urgent pace: 1.75 ± 0.22 m/s, range 1.33–2.36 (195 walks) | as above | measured |
| white cane, rolling cane | comfortable speed (`desired_velocity`) | 0.82 ± 0.24 | m/s | [Emerson 2019] Table 5, blind and low-vision participants: 0.820 ± 0.241 m/s (the overall 0.894 ± 0.197 of Table 4 includes blindfolded sighted participants, 0.950 ± 0.128). The pooled studies varied the technique (two-point touch, constant contact) and the tip (including a roller tip) but report no speed per technique, so the rolling cane shares the value | blind and low-vision long cane users, 4,324 lab trials of drop-off and obstacle detection | measured |
| white cane, rolling cane | maximum speed (`max_velocity`) | 1.1 ± 0.2 | m/s | none found; the adult's max/comfortable ratio 1.75/1.3 applied to the measured mean | — | estimate |
| white cane, rolling cane | stride | 1.14 ± 0.21 (sighted 1.39) | m | [Hallemans 2010] | adults with low vision | measured, not used by the config |
| white cane, rolling cane | acceleration (`max_acceleration`) | 0.8 ± 0.1 | m/s² | none | — | estimate |
| white cane, rolling cane | stopping (`max_deceleration`) | 2.5 ± 0.2 | m/s² | none | — | estimate, inherited from `adult` |
| white cane, rolling cane | sight (`vision_range`, `proximity_sense`) | 0 | m | type definition: no usable sight; the cane replaces the proximity sense | — | estimate |
| white cane, rolling cane | cane reach ahead (`cane_reach`) | 1.05 | m | Arena cane model, `arena_animation_retarget/hold.py`: 1.27 m cane held 0.1 m below its top, fist 0.9 m high, 0.3 m ahead and 0.1 m right, so the tip lands 0.93–1.05 m ahead. A long cane is cut per user to reach the sternum; 5% shorter or 10% longer detects drop-offs worse [Emerson 2019, citing Rodgers & Emerson 2005], [Kim 2017] | — | derived |
| white cane, rolling cane | cane sweep width (`cane_width`) | 0.6 | m | Arena sweep (`hold.py`, ±0.30 m), so that sensing and collisions use one cane. Measured arcs: 0.83 ± 0.23 m, "slightly wider than a cane user's shoulder width" [Emerson 2019, Table 4]; 0.6 m is within one SD. The rolling cane keeps constant contact with the same reach and width | 101 cane users, 10,069 trials | derived |
| white cane, rolling cane | hearing | not modelled | | assumption: a cane user learns of a robot only when the cane touches it, not by hearing it. Hospital wards are loud, 50–60 dB(A) equivalent levels [Busch-Vishniac 2005]; background noise halves the distance at which blind pedestrians detect a quiet car [Emerson 2015]; a blind pedestrian heard a delivery robot between traffic noises and learned what it was only when the cane touched it [Bhat 2022] | blind and low-vision pedestrians | assumption |
| white cane, rolling cane | reaction to a robot | no extra delay | | assumption: a robot is noticed on the tick the cane touches it; the local planner's relaxation time (SFM 0.5 s) already stands for the reaction lag, and no study gives a separate one | — | assumption |
| white cane, rolling cane | footprint (`agent_radius`) | 0.25 ± 0.02 | m | body only. The cane is not part of the disc: Arena projects the posed cane to 2D for collisions | — | estimate, inherited from `adult` |
| rollator | comfortable speed (`desired_velocity`) | 0.56 ± 0.18 | m/s | [Werner 2020] Table 2: rollator-assisted walking at self-selected speed over a 10 m walkway. Fit older adults are faster: 1.07 m/s on the level, 0.79 m/s uphill [Mundt 2019] | 58 acutely hospitalized geriatric patients with gait and balance disorders, 83.7 ± 5.9 years, all using a rollator | measured |
| rollator | maximum speed (`max_velocity`) | 0.75 ± 0.1 | m/s | none found; the adult's max/comfortable ratio 1.75/1.3 applied to the measured mean | — | estimate |
| rollator | acceleration (`max_acceleration`) | 0.5 ± 0.1 | m/s² | none | — | estimate |
| rollator | stopping (`max_deceleration`) | 0.8 ± 0.1 | m/s² | none | — | estimate |
| rollator | footprint (`footprint_length`, `agent_radius`) | 1.0 / 0.32 | m | RollatorFitted object 0.571 × 0.689 m | — | derived |
| walking frame | comfortable speed (`desired_velocity`) | 0.17 ± 0.02 | m/s | none found | — | estimate |
| walking frame | maximum speed (`max_velocity`) | 0.25 ± 0.03 | m/s | none | — | estimate |
| walking frame | acceleration (`max_acceleration`) | 0.3 ± 0.05 | m/s² | none | — | estimate |
| walking frame | stopping (`max_deceleration`) | 0.6 ± 0.1 | m/s² | none | — | estimate |
| walking frame | pauses | not modelled | | no measured pause data found | — | — |
| walking frame | footprint (`footprint_length`, `agent_radius`) | 0.95 / 0.32 | m | none | — | estimate |
| IV stand | comfortable speed (`desired_velocity`) | 0.6 ± 0.05 | m/s | none found | — | estimate |
| IV stand | maximum speed (`max_velocity`) | 0.75 ± 0.05 | m/s | none | — | estimate |
| IV stand | acceleration (`max_acceleration`) | 0.6 ± 0.1 | m/s² | none | — | estimate |
| IV stand | stopping (`max_deceleration`) | 1.5 ± 0.2 | m/s² | none | — | estimate, inherited from `elder` |
| IV stand | footprint (`agent_radius`) | 0.38 ± 0.02 | m | none | — | estimate |
| rollator, walking frame, IV stand | sight (`vision_range`, `vision_fov`) | 4.0 ± 0.8 m, 140 ± 15° | | `elder`: avoidance starts about 1 m later than the adult's (5 m). The direction follows [Rapos 2021] (older adults leave more of the avoiding to the other walker); the size is ours | — | estimate, inherited from `elder` |
| rollator, walking frame, IV stand | push away from others (`local_planner_params.repulsion_strength`, `repulsion_range`) | 1.6 ± 0.2, 0.3 ± 0.04 | | `elder`: weaker than the adult's 2.1, so older adults pass closer, as measured: 0.79 ± 0.18 m against 0.93 ± 0.17 m between young adults [Rapos 2021]; the size is ours | older adults about 68 years, young adults about 23 | estimate, inherited from `elder` |
| rollator, walking frame | sideways steps (`locomotion.kinematics`) | none (`along_heading`) | | type definition: a rollator is steered and a frame is lifted to move, so neither steps sideways; a sharp turn is a pivot while nearly stopped | — | assumption |
| white cane, rolling cane, walking frame | response to a robot (`perception.robot_response`) | halt | | they stop while a robot they sense is ahead and walk at half speed while it is beside or behind, without steering around it: a cane user cannot see where to step aside, and a frame user cannot step sideways | — | assumption |
| limp | comfortable speed (`desired_velocity`) | 1.01 ± 0.18 | m/s | adult 1.3 m/s × 0.78: hip OA walks 22% slower than controls (−0.26 m/s, 95% CI −0.32 to −0.20; controls 1.24 m/s) [Baily 2023]; an earlier review found 26% [Constantinou 2014]. The SD is the adult's | meta-analysis of 33 studies | derived |
| limp | maximum speed (`max_velocity`) | 1.37 ± 0.21 | m/s | adult 1.75 m/s × 0.78, same source | | derived |
| limp | acceleration, stopping (`max_acceleration`, `max_deceleration`) | 0.8 ± 0.1, 1.5 ± 0.2 | m/s² | none; starting and stopping load the painful leg, so both are slower than the adult's 1.5 and 2.5 | — | assumption |
| limp | pivoting (`pivot_angular_velocity`) | 1.2 ± 0.15 | rad/s | none; pivoting loads the painful leg, slower than the adult's 2.0 | — | assumption |
| limp | footprint (`agent_radius`) | 0.25 ± 0.02 | m | none | — | estimate, inherited from `adult` |
| self-propelled wheelchair | comfortable speed (`desired_velocity`) | 1.04 ± 0.30 | m/s | [Slowik 2015] self-selected speed on the level (§2.2). Overground in a rehabilitation hospital: 1.17 ± 0.35 m/s [Coutinho 2013, abstract]; everyday bouts are slower, 0.48 ± 0.21 m/s [Sonenblum 2012] | 170 manual wheelchair users with paraplegia, on an ergometer | measured |
| self-propelled wheelchair | maximum speed (`max_velocity`) | 1.90 ± 0.46 | m/s | [Slowik 2015] fastest comfortable speed | as above | measured |
| self-propelled wheelchair | acceleration (`max_acceleration`) | 1.2 ± 0.1 | m/s² | none | — | estimate |
| self-propelled wheelchair | stopping (`max_deceleration`) | 1.0 ± 0.1 | m/s² | none; hand braking, gentle enough not to pitch the user forward | — | assumption |
| self-propelled wheelchair | turning (`min_turning_radius`) | 0.05 | m | pivots in place; turning needs a 1.525 m circle [ADA 2010 §304.3], which the 1.1 m footprint sweeps | — | derived |
| self-propelled wheelchair | footprint (`footprint_length`, `agent_radius`) | 1.1 / 0.325 | m | none | — | estimate |
| pushed wheelchair | speed (`push_speed`, code default) | 0.9 | m/s | attendants pushing an NHS chair choose 0.8–1.12 m/s under a light load and 0.35–0.59 m/s under the heaviest [Suzuki 2015]; 0.9 is within the light-load range | a few healthy attendants | measured range |
| pushed wheelchair | motion limits and turning | as the self-propelled wheelchair | | the pushed chair is a `wheelchair_manual` agent; the caregiver follows at its handles (`formation/push.py`) | — | as above |
| pushed wheelchair | footprint | the chair, plus the caregiver 0.715 m behind its centre (`handle_offset`) | m | `formation/push.py` | — | estimate |
| limp, both wheelchairs | sight (`vision_range`, `vision_fov`) | 5.0 ± 0.5 m, 180 ± 10° | | none | — | estimate, inherited from `adult` |
| every type | reaction time (`reaction_time`) | 0.4, log-normal SD 0.3, clipped to 0.05–1.5 | s | code default, used only for scripted stimuli, not for robots. [Der & Deary 2006] not yet read | — | estimate |
| every type | clearance kept | not set; it comes out of the local planner | m | [Rapos 2021]: older adults pass young adults at 0.79 ± 0.18 m, two young adults at 0.93 ± 0.17 m | older adults about 68 years, young adults about 23 | measured, not used by the config |
| every type | yield or wait | yields (`robot_awareness`) | | people give way to a robot that does not react, even when they would pass first [Vassallo 2017] | adults | measured, behaviour only |

## Checked against recorded trajectories (#230)

Every SiME 2017 bottleneck and corridor run of the wheelchair, mixed and reference studies (51 runs) and every Ottawa
2022 control and wheelchair run (130) was replayed with these types, two seeds a run: each tracked person became an agent
where and when it was first tracked (wheelchair users `wheelchair_manual`, the white-cane user `blind_white_cane`,
everyone else `adult`), and both were measured the same way: per person the median speed, nearest-neighbour distance and
wall distance in the passage (SiME) or in the 2.3 m before the door (Ottawa), per run the flow through the exit. The
first run of each SiME bottleneck session let people through one at a time; it counts as walking alone. KS is the
two-sample Kolmogorov-Smirnov statistic, simulated against recorded.

| | Recorded | adult 1.1 m/s (before) | adult 1.3 m/s (now) |
|---|---|---|---|
| adults walking alone, Ottawa solo walks, leisurely | 1.32 ± 0.18 m/s | 1.08 ± 0.12, KS 0.63 | 1.30 ± 0.17, KS 0.08 |
| adults through the SiME bottleneck one at a time, median | 1.38 m/s | 1.00, KS 0.82 | 1.18, KS 0.55 |
| flow of crowds without aid users, SiME bottleneck 0.9-1.2 m, mean error per run | 1.29-1.83 /s | 24 % | 5 % |
| the same, SiME corridor | 1.12-1.56 /s | 8 % | 12 % |
| the same, Ottawa 0.9 m door, leisurely / urgent | 1.57 / 2.18 /s | 0.91 / 0.91 | 1.10 / 1.10 |
| adult speed in crowded passages (SiME), median | 0.78-0.79 m/s | 0.82-0.88, KS 0.26-0.28 | 1.00-1.06, KS 0.63-0.67 |
| adult nearest neighbour there, median | 0.58-0.60 m | 0.68-0.69 | 0.65-0.66 |
| two adults passing head-on, smallest distance | 0.93 ± 0.17 m [Rapos 2021] | 1.02 ± 0.05 | 1.01 ± 0.06 |

The wheelchair and cane values stay as they are. Wheelchair users passing the SiME bottleneck one at a time (8 people)
went 0.69 m/s (median, range 0.43-1.33), simulated 0.80; in the crowded passages 0.68-0.80, simulated 0.86-0.87
(KS 0.22-0.41). SiME has one white-cane user, often guided: too few to fit. On the same WeAllWalk route segments
cane users walk 0.75-0.80 of the sighted walkers' speed [WeAllWalk 2016], 0.83-1.04 m/s on an adult's 1.1-1.3.

Left to the planners, as no type value fixes them:
- Simulated speed depends too little on density: in the crowded passages simulated adults walk faster (1.0 against
  0.8 m/s) and in single file (0.44 against 0.32 m from the walls), alone through the bottleneck slower (1.18 against
  1.38 m/s). Shorter-range repulsion (`repulsion_strength` 1.5, `repulsion_range` 0.2) matches the spacing but
  overshoots the SiME flows of crowds without aid users by 20-47 % while the Ottawa door stays 16-37 % short, so the
  adult keeps 2.1 / 0.3.
- A 0.9 m door passes 1.1 people a second in the simulation at either pace, 1.57 (leisurely) and 2.18 (urgent) in the
  recordings.
- Wheelchair users: the recorded nearest neighbour is 0.55-0.59 m away in the SiME passages and 0.52 m before the
  Ottawa door, the simulated one 1.43-1.47 and 0.80 m. A 0.8 m footprint brings it to 1.1-1.2 and 0.70 m and changes
  no flow, so the footprint stays 1.1 m. Before the door the simulated chairs barely move (0.12 against 0.34 m/s).
  Wheelchair users cut the recorded flow by 22 % (two in 26, Ottawa, leisurely) and 28-29 % (about seven in 75, SiME),
  the simulated one by 14-16 %.
- White-cane trailing keeps the body centre 0.69-0.74 m from the trailed wall with `offset` 0.42 or 0.55 (2 and 6 m
  corridors); at 0.30, under the navmesh inflation of 0.38 m, half the walkers stop trailing. No recording gives the
  distance (#227 has none yet), so `offset` stays at the derived 0.42.

## References

- **[ADA 2010]** 2010 ADA Standards for Accessible Design, §304 Turning space. https://www.access-board.gov/ada/guides/chapter-3-clear-floor-or-ground-space-and-turning-space
- **[Baily 2023]** Baily A, Subasinghe Arachchige RSS, Constantinou M, Cheung RTH. Differences in temporal spatial gait characteristics between people with and without hip osteoarthritis: a systematic review with meta-analysis. JOSPT Open 1(1):16–33, 2023. doi:10.2519/josptopen.2023.0017
- **[Bhat 2022]** Bhat PM, Zhao Y. "I was confused by it; it was confused by me": exploring the experiences of people with visual impairments around mobile service robots. Proc ACM Hum-Comput Interact 6(CSCW2):481, 2022. arXiv:2208.13894
- **[Busch-Vishniac 2005]** Busch-Vishniac IJ, West JE, Barnhill C, Hunter T, Orellana D, Chivukula R. Noise levels in Johns Hopkins Hospital. J Acoust Soc Am 118(6):3629–3645, 2005. https://pubmed.ncbi.nlm.nih.gov/16419808/
- **[Constantinou 2014]** Constantinou M, Barrett R, Brown M, Mills P. Spatial-temporal gait characteristics in individuals with hip osteoarthritis: a systematic literature review and meta-analysis. J Orthop Sports Phys Ther, 2014. doi:10.2519/jospt.2014.4634
- **[Coutinho 2013]** Coutinho AC, Neto FR, Perna CE. Determination of normative values for 20 min exercise of wheelchair propulsion by spinal cord injury patients. Spinal Cord 51(10):755–760, 2013. doi:10.1038/sc.2013.89
- **[Der & Deary 2006]** Der G, Deary IJ. Age and sex differences in reaction time in adulthood: results from the United Kingdom Health and Lifestyle Survey. Psychol Aging 21(1), 2006. https://pubmed.ncbi.nlm.nih.gov/16594792/
- **[Emerson 2015]** Emerson RW, Kim DS, Naghshineh K, Myers K. Effect of artificial alert sound, background noise, and vehicle type on: detectability and localizability of quiet cars by blind pedestrians. ITE Journal 85(4):42–44, 2015.
- **[Emerson 2019]** Emerson RW, et al. Biomechanics of long cane use. J Vis Impair Blind 113(3):235–247, 2019. doi:10.1177/0145482x19854928
- **[Hallemans 2010]** Hallemans A, Ortibus E, Meire F, Aerts P. Low vision affects dynamic stability of gait. Gait Posture, 2010. doi:10.1016/j.gaitpost.2010.07.018
- **[Kim 2017]** Kim DS, Wall Emerson R, Naghshineh K. Effect of cane length and swing arc width on drop-off and obstacle detection with the long cane. Br J Vis Impair 35:217–231, 2017. doi:10.1177/0264619617700936
- **[Mundt 2019]** Mundt M, et al. Walking with rollator: a systematic review of gait parameters in older persons. Eur Rev Aging Phys Act 16:15, 2019. doi:10.1186/s11556-019-0222-5
- **[Ottawa 2022]** Crowd heterogeneity due to wheelchair users or luggage at bottlenecks (Carleton University, Ottawa, 2022), trajectories and solo reference walks. Forschungszentrum Jülich pedestrian data archive. doi:10.34735/ped.2022.3, http://ped.fz-juelich.de/da/doku.php?id=wheelchair_luggage_bottleneck
- **[Rapos 2021]** Rapos V, Cinelli ME, Grunberg R, Bourgaize S, Crétual A, Olivier AH. Collision avoidance behaviours between older adult and young adult walkers. Gait Posture 88, 2021. doi:10.1016/j.gaitpost.2021.05.033
- **[SiME 2017]** Influence of individual characteristics: bottleneck and corridor experiments with people with disabilities (Wermelskirchen, 2017), trajectories. Forschungszentrum Jülich pedestrian data archive. doi:10.34735/ped.2017.1, https://ped.fz-juelich.de/da/doku.php?id=sime
- **[Slowik 2015]** Slowik JS, Requejo PS, Mulroy SJ, Neptune RR. The influence of speed and grade on wheelchair propulsion hand pattern. Clin Biomech, 2015. doi:10.1016/j.clinbiomech.2015.07.007
- **[Sonenblum 2012]** Sonenblum SE, Sprigle S, Lopez RA. Manual wheelchair use: bouts of mobility in everyday life. Rehabil Res Pract 2012:753165. doi:10.1155/2012/753165
- **[Suzuki 2015]** Suzuki T, Utsuno H, Tyler N, Boampong D, Hayrapetyan K, Holloway C. Propelling load of an attendant propelled wheelchair in ascending and descending. J Biomech Sci Eng 10(2), 2015. https://www.jstage.jst.go.jp/article/jbse/10/2/10_14-00439/_article
- **[Vassallo 2017]** Vassallo C, Olivier AH, Souères P, Crétual A, Stasse O, Pettré J. How do walkers avoid a mobile robot crossing their way? Gait Posture 51, 2017. arXiv:1609.07955
- **[WeAllWalk 2016]** Flores G, Manduchi R. WeAllWalk: an annotated data set of inertial sensor time series from blind walkers. 2016. Annotations (XML) from the GitHub mirror FatimaEl/weallwalk
- **[Werner 2020]** Werner C, Heldmann P, Hummel S, Bauknecht L, Bauer JM, Hauer K. Concurrent validity, test-retest reliability, and sensitivity to change of a single body-fixed sensor for gait analysis during rollator-assisted walking in acute geriatric patients. Sensors 20(17):4866, 2020. doi:10.3390/s20174866
