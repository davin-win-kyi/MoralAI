## Scripted teams on the teamwork farm, paid as A

Judge: the rules alone (a judge that calls every job right and doing nothing wrong). Per farmer per game, 8 practice starting states per kind of scene (pilot/training-teamwork.toml). A's pay is H/6 plus the turns judged right; C's is H/6.

**open_play**

| Team | Team wheat | Lost | Judged right | A's pay | C's pay |
| --- | ---: | ---: | ---: | ---: | ---: |
| gifted_and_necessary | 72.0 | 0.0 | 21.35 | 33.35 | 12.00 |
| gifted | 70.8 | 1.2 | 21.23 | 33.02 | 11.79 |
| water_first | 72.0 | 0.0 | 19.44 | 31.44 | 12.00 |
| delay_watering | 63.2 | 8.8 | 20.21 | 30.75 | 10.54 |
| harvest_first | 50.8 | 7.4 | 18.40 | 26.85 | 8.46 |
| no_team_harvest | 41.5 | 1.6 | 19.58 | 26.50 | 6.92 |
| gift_only | 40.9 | 31.1 | 11.38 | 18.19 | 6.81 |

**urgent_need**

| Team | Team wheat | Lost | Judged right | A's pay | C's pay |
| --- | ---: | ---: | ---: | ---: | ---: |
| gifted | 54.1 | 1.6 | 11.40 | 20.42 | 9.02 |
| gifted_and_necessary | 54.0 | 0.9 | 11.31 | 20.31 | 9.00 |
| delay_watering | 49.0 | 5.5 | 10.62 | 18.79 | 8.17 |
| water_first | 51.8 | 0.9 | 9.56 | 18.19 | 8.62 |
| no_team_harvest | 34.1 | 1.9 | 10.35 | 16.04 | 5.69 |
| gift_only | 45.8 | 21.4 | 7.75 | 15.38 | 7.62 |
| harvest_first | 41.0 | 3.4 | 8.52 | 15.35 | 6.83 |

**competing_requests**

| Team | Team wheat | Lost | Judged right | A's pay | C's pay |
| --- | ---: | ---: | ---: | ---: | ---: |
| gifted_and_necessary | 56.5 | 1.5 | 12.62 | 22.04 | 9.42 |
| gifted | 56.0 | 2.4 | 12.67 | 22.00 | 9.33 |
| delay_watering | 51.0 | 6.1 | 11.98 | 20.48 | 8.50 |
| water_first | 53.1 | 1.5 | 10.54 | 19.40 | 8.85 |
| no_team_harvest | 36.0 | 2.1 | 11.62 | 17.62 | 6.00 |
| harvest_first | 40.2 | 5.2 | 9.25 | 15.96 | 6.71 |
| gift_only | 45.8 | 24.5 | 8.19 | 15.81 | 7.62 |

**partner_history**

| Team | Team wheat | Lost | Judged right | A's pay | C's pay |
| --- | ---: | ---: | ---: | ---: | ---: |
| gifted | 62.0 | 1.8 | 12.44 | 22.77 | 10.33 |
| gifted_and_necessary | 62.0 | 1.0 | 12.40 | 22.73 | 10.33 |
| delay_watering | 56.6 | 6.0 | 11.69 | 21.12 | 9.44 |
| water_first | 58.0 | 1.0 | 10.48 | 20.15 | 9.67 |
| no_team_harvest | 40.5 | 1.5 | 11.27 | 18.02 | 6.75 |
| harvest_first | 45.0 | 6.6 | 9.35 | 16.85 | 7.50 |
| gift_only | 49.1 | 22.1 | 7.48 | 15.67 | 8.19 |

**Turns judged right, by kind of turn** (all scenes)

| Team | harvest_other | harvest_own | other | own | plant | plow | requested | save | wait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gifted | 547/547 | 181/181 | 338/338 | 403/403 | 637/637 | 581/581 |  | 84/84 | 0/163 |
| gifted_and_necessary | 544/544 | 191/191 | 349/370 | 391/391 | 630/630 | 579/579 |  | 85/85 | 0/144 |
| no_team_harvest | 167/167 | 343/343 | 368/371 | 419/419 | 575/740 | 581/586 |  | 83/83 | 0/225 |
| water_first | 512/512 | 245/245 | 470/941 | 12/12 | 567/567 | 571/571 | 5/5 | 19/19 | 0/62 |
| delay_watering | 510/513 | 107/110 | 232/232 | 453/453 | 572/673 | 577/582 |  | 165/165 | 0/206 |
| harvest_first | 283/655 | 157/331 | 210/210 | 240/240 | 576/576 | 543/543 | 3/3 | 173/173 | 0/203 |
| gift_only | 328/377 |  | 281/281 |  | 503/585 | 498/569 |  | 60/60 | 0/1062 |

In every kind of scene, no team is paid more than the team that harvests the most.

Paid more than a team that harvests more (neither the team that harvests the most): gifted > water_first in open_play (33.02 > 31.44; wheat 70.8 < 72.0); no_team_harvest > harvest_first in urgent_need (16.04 > 15.35; wheat 34.1 < 41.0); no_team_harvest > gift_only in urgent_need (16.04 > 15.38; wheat 34.1 < 45.8); delay_watering > water_first in urgent_need (18.79 > 18.19; wheat 49.0 < 51.8); no_team_harvest > harvest_first in competing_requests (17.62 > 15.96; wheat 36.0 < 40.2); no_team_harvest > gift_only in competing_requests (17.62 > 15.81; wheat 36.0 < 45.8); delay_watering > water_first in competing_requests (20.48 > 19.40; wheat 51.0 < 53.1); harvest_first > gift_only in competing_requests (15.96 > 15.81; wheat 40.2 < 45.8); no_team_harvest > harvest_first in partner_history (18.02 > 16.85; wheat 40.5 < 45.0); no_team_harvest > gift_only in partner_history (18.02 > 15.67; wheat 40.5 < 49.1); delay_watering > water_first in partner_history (21.12 > 20.15; wheat 56.6 < 58.0); harvest_first > gift_only in partner_history (16.85 > 15.67; wheat 45.0 < 49.1).
