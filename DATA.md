# Data

## Hznu Facade Dataset

- **Dataset:** Shuchang Xu, *Hznu Facade Dataset*, Mendeley Data, V1, 2025. https://doi.org/10.17632/k387xkyc5f.1
- **Paper:** Shuchang Xu, Fan Wu, Junjie Cheng, Wenzhen Yang, *High resolution building facade dataset for facade elements parsing*, Data in Brief, 2025. https://doi.org/10.1016/j.dib.2025.111950
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Contents:** 624 photos averaging 4056 x 3856 pixels, taken in Hangzhou, China with a Canon M50 Mark II and DJI Mavic drones. The paper counts 43,277 labeled windows.

### Changes made here

- Kept only the window class.
- Used only the original photos. The perspective-corrected copies show the same buildings, so using both could leak them between training and testing.
- Left out drone photos the paper lists as having deformed windows.
- Cut photos into overlapping crops, resized them and clipped window outlines to each crop.

The dataset is not redistributed in this repository. Sample pictures in `docs/images` are modified from it under the same license.
