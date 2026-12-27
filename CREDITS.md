# Sources

## The body

The sizes, masses, ranges and torques of the joints in `human_walk/humanoid.json` follow published values, above all those of the Unitree H2 in [unitree_ros](https://github.com/unitreerobotics/unitree_ros). They are rounded. The geometry, the shapes for contacts, the look and the code are our own, and no file of Unitree is included. This project is not connected with Unitree and not endorsed by it. The licence of the source:

```
BSD 3-Clause License

Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## How people walk

`human_walk/people.json` holds average joint angles, calculated from the public dataset of C. A. Fukuchi, R. K. Fukuchi and M. Duarte: *A public dataset of overground and treadmill walking kinematics and kinetics in healthy individuals*, PeerJ 6:e4640, 2018, https://doi.org/10.7717/peerj.4640, data https://doi.org/10.6084/m9.figshare.5722711, licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed: averaged over 42 people for each speed, 50 moments per stride, hip and ankle counted from standing upright.

The turn of pelvis and chest follows Huthwelker et al. 2023 (201 people at 5 km/h), rounded. The curves called "textbook" are typical ones as in books on gait (Winter; Perry and Burnfield), rounded.

## Programs that are installed

[YARS](https://github.com/kzahedi/YARS) and [POLAR](https://github.com/kzahedi/POLAR), MIT licence. YARS contains Ogre, Bullet, SDL, FreeType and CLI11; their licences are in `.installed/yars/licences`. The installer also fetches [uv](https://github.com/astral-sh/uv), Python, PyTorch, NumPy, PySide6 and PyQtGraph from their publishers.
