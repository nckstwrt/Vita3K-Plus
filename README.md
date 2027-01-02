# Vita3K+

A fork of Vita3K with additional game compatibility and rendering fixes. All credit for the emulator itself belongs to the Vita3K team.

## Download

https://github.com/nckstwrt/Vita3K-Plus/releases

## Android notes

> [!IMPORTANT]
> **Snapdragon / Adreno:** Use Turnip drivers for the best compatibility.

> [!IMPORTANT]
> **Mali Users:** There are things that will definitely not work and most likely never work with Mali. Very little I can (or want) to do about that I'm afraid.

> [!IMPORTANT]
> **Freezing or hangs:** Enable **Accurate Thread Scheduling** in Graphics settings (which is the new default).  
> This is needed for games such as *Dead or Alive 5 Plus*, *Sonic*, *Samurai Warriors 3*, etc.
> Sonic might require you set Guest Cores to 1 to start up

## Enhancements

# v1.5 - Released 2nd Januart 2027
- **Killzone** - Pipeline stutters reduced significantly on high-end devices
- **Gravity Rush** - Graphics fixes
- **Ninja Gaiden Sigma** - Fix for Rachel's hair not rendering
- **Gran Turismo 3 - Homebrew** - Fixed graphics rendering
- **Geten no Hana with Yume Akari - Aizouban** - Crash fix
- **My Singing Monsters** - Graphics, RTC Clock, Dialog Text fixed
- **Need For Speed Series - Homebrew** - Graphics fixes
- **F1 2011** - Distance clamping fixes on Mali (fixes certain camera views)
- **Resident Evil Revelations 2** - Fixes freezing (JIT warmup/reuse)
- **Sly Cooper** - Dance sequence fixes (stops it running too fast and breaking)
- **Injustice** - Fix for crashing with Mali/Double Buffer
- **Rayman Legends** - Freeze/crash fix when saving (at end of levels)
- **Modnation Racer** - Fixes boost flames rendering and shadows
- **Shin Gundam Musou** - Fix for planet rendering
- **Gundam Seed** - Black rendering effect fix
- **Gundam Breaker 3** - Fixed saved games on Android
- **Deus Ex: The Fall** - Trigger and graphics fixes
- **Need For Speed: Most Wanted** - Fix fences not being transparent
- **RESOGUN** - Graphics fixes
- **Minecraft** - Fixed flowers and some textures having slight corruption
- **Installing** - Will now tell you if the install failed or if you ran out of disk space when installing
- **Simplification** - Remove Disabled Memory Mapping, Standard Rendering Accuracy and Disabling of Surface Sync
- **Ports** - Lots of fixes to better support all the new ports coming out for the Vita
- **Ally X** - Crash fix for this device

# v1.4 - Released 6th November 2026
- **Battle Pentagram** - Now working with Mali
- **UPPERS** - Was freezing in v1.3, now fixed again
- **Call of Duty** - Shadows fixed on Turnip for Adreno 6xx devices
- **WRC 3** - Now working on Mali + Double Buffer memory mapping options
- **Epic Mickey** - Now working on Mali (Fixes graphics issues)
- **J-Stars** - Now working on Mali (Fixes graphics issues)
- **Killzone** - Haze/Mist/Fog now drawing correctly, FPS Hack now works to play at 60fps
- **Grim Fandango** - Fixes videos playing at double speed
- **FIFA 13 + FIFA Football** - Automatically applies the Flie Loading Delay required for the game to start
- **Uncharted** - Fix Camera use so Chapter 13 is easier to get past
- **No Heroes Allowed: No Puzzles Either!** - Fixed colours/graphics
- **Zero Escape: Zero Time Dilemma** - Loading and graphics fixed
- **God Eater 2: Rage Burst** - Attempted fix for Rage Burst locking
- **Mali Vertex Improvements** - Fixes vertex issues on Mali games (Don't expect Miracles!)
- **Low Memory Device Improvements** - Now can run games like Killzone on low memory devices (like Retroid Flip 1 (4GB RAM))
- **Lots of little additions** - Gamepad improvements, upstream additions (cheat db + home screen shortcuts), etc

# v1.3 - Released 18th October 2026
- **Pixeljunk Shooter ultimate** - Sound glitches fixed
- **UNDER NIGHT IN-BIRTH** - Fixed flickering
- **Madoka Magica - The Battle Pentagram** - Graphics fixes
- **Ratchet & Clank** - Vertex renderering fixes
- **Samurai Warriors 4** - Fix for freezing
- **Samurai Warriors 3** - Fix for freezing
- **Rayman Legends** - Fix for level end freeze
- **MotoGP 14** - Fix for audio stuttering on Android
- **Killzone** - Fix for crashing on some Android devices
- **DariusBurst CS** - Graphics fix
- **WRC 3** - Car Graphics Fix
- **MLB 15** - Fix startup crash (still has minor flickering before reaching title screen but otherwise fine)
- **Epic Mickey 2** - Fix for Turnip devices. Still will have some graphics issues on most Mali devices.
- **Jak & Daxter Trilogy** - Start up and Graphics fixed
- **One Piece** - Graphics issues (black blocks/lines) fixed
- **Hatsune Miku** - Broken song's video crashes fixed
- **The Amazing Spider-Man** - Fix shadows (flickering)
- **Metal Gear Solid 3** - Subtitles and Audio no longer out of sync
- **Android 17** - Fix for Turnip to work on Android 17/OneUI 9 devices
- **Audio Fixes** - cubeb and SDL audio should no longer crackle/stutter/pop/cut out/etc
- **Mali Fixes** - Don't expect miracles! But now DOA5 works fine on my Mali S21 :)

# v1.2 - Released 30th Sept 2026
- **Soul Sacrifice Delta** - Outline missing regression + floor textures fixed (Thanks doctorthoss and NaGaa95!)
- **Madden 13** - Commentary + Crowd sounds working + Load/Save Fixes
- **Mortal Kombat** - Broken video colours fixed
- **Ridge Racer** - Reflections fixed
- **Resistance** - Fixed level not fully loading on slower devices
- **Ragnarok Odyssey ACE** - Graphics now working correctly on Android
- **Demon Gaze** - Now loads into game
- **Super Hero Nation** - Cloud Graphics Fixed
- **Dragon Quest Heroes II** - No longer crashes when in game
- **Ys VIII** - Lacrimosa of Dana - regression issue fixed
- **Need For Speed** - Fixed Anisotropic Filtering + Crash sounds
- **Gundam Breaker 3** - Corrected minor mech drawing issues
- **Epic Mickey 2** - Fixed the broken white parts of the graphics
- **Fifa 15** - Commentary audio working + Crowd graphics fixed
- **Skullgirls 2nd Encore** - Fix background and character graphics
- **Dead Or Alive Xtreme 3** - Graphics fixed
- **Ys Celcetta** - Fixed not loading on Android
- **Jet Set Radio** - Game booting and Graphics Fixed
- **Golden Time** - Game now booting and running fine
- **Shin Gundam Mosou** - Fix missing laser/effect graphics. Fix voices/dialogue. (thanks to mohawku-bit's Enhanced version which was used as a reference)
- **Injustice** - Gods Among Us - Projectiles now show
- **Uncharted** - Fix for camera pictures being green
- **MotoGP 14** - Fixed bike being black
- **Silent Hill** - Graphics fixed - Set Settings->Emulator->File Loading Delay = 3ms. Thanks to the ThePr⌀fessor!
- **Mali Vertex Issue** - Fixes some vertices appearing stretched (e.g. The title screen butterfly in Soul Sacrifice Delta)
- **Double Buffer Improvements** - Mali generally will fallback to Double Buffer (even with other memory mappings selected). So this should make Mali significantly better.
- **Adreno 6xx + Turnip** - Fix for black checkered pattern sometimes appearing in some games

# v1.1 - Released 13th Sept 2026
- **Dead Or Alive 5 Plus** - Working - On Android requires Adreno, Turnip and the new setting Thread Scheduling Accuracy On
- **Metal Gear Solid 3** - Freezes fixed/worked around. Blending graphics fixed. On-Screen Touchpad fixes.
- **Resistance** - Rendering issues fixed on Android (for Turnip devices - Mali can still have issues)
- **Assassin's Creed III: Liberation**: Sound issues resolved
- **Killzone** - Fix for the crash occurring at level 5
- **Neptunia Re;Birth1** - Fix for crash after selecting New Game and background images not showing
- **Little Big Planet** - "Vignette" shading and background images fixed
- **Ys: Memories of Celcetta** - Graphics Fixed
- **Ragnarok Odyssey ACE** - Graphics Fixed
- **Ninja Gaiden Sigma 2 Plus** - Graphics Fixed
- **ModNation: Racers Road Trip** - Regression Fixed
- **RESOGUN** - Graphics issues now fixed
- **Omega Labyrinth** - Loading fixed by nishinji
- **Dynasty Warriors 8** - Fixed text/graphics clipping
- **Samurai Warriors 3** - Use Accurate Thread Scheduling to workaround loading bugs
- **Gundam Breaker 3** - Graphics Fixed
- **SteamWorld Dig** - Loads and plays
- **UPPERS** - Graphics Fixed
- **Madden 13** - Face textures + Crowd fixed 
- **Oddworld: New'n'Tasty** - Graphics Fixed
- **God Eater 2 Rage Burst** - Graphics Fixed
- **Sword Art Online** - Latest game patch now works
- **Disgaea 3** - Saving & Loading now work. liblocation implemented to hopefully stop the 50 min crashes.
- **Borderlands 2** - Shorten time it checks for PSN
- **Evil Corps From Hell** - Loading and graphics fixed
- **Tearaway** - Graphics Fixed
- **Ultimate Marvel vs Capcom 3** - Graphics Fixed
<!-- -->
- Defaults now to External Host for Windows and Page Table on Android. **Use these Memory Mapping options for the best compatibility**
- Lots of memory, timing, stability, IME and sound improvements
- Thanks to Reyes for all his help testing!

# v1.0
- **Killzone** Plays well and looks amazing
- **Resistance** Colours are now all good. Intermittent freezing has been fixed.
- **Assassin's Creed III: Liberation**: Graphical issues fixed
- **LittleBigPlanet**: Missing backgrounds, starting sounds and other graphics fixed
- **Need for Speed: Most Wanted**: floating badges fixed, headlights through the road fixed, sound fixed (mostly).
- **Call of Duty: Declassified** Boots and plays well now
- **Uncharted** Now plays at any resolution plus minor fixes
- **Devious Dungeon** Now launches fine
- **Sonic Transformed** Plays well and looks amazing (new per game thread accuracy setting to ensure a good startup)
- **Spider-Man** No longer sometimes hangs on load.
- **Helldivers** No longer sometimes crashes at startup
- **Soul Sacrifice Delta**: Graphical issues fixed
- **Minecraft** was a white screen in Vulkan, now fixed
- **Kancolle Kai** Now plays without getting stuck at the difficulty selection screen
  
Hopefully a lot of crash bugs and freezing have been fixed by these changes. Other games may now be a lot better or possibly worse with this version.

## Notes

- The settings now default to High Quality
- These updates were designed with higher-end devices in mind. Although I have attempted to make them work and tested on Mali based devices (i.e. Killzone works fine on a Mali-G78 MP14 device I have) that is not the goal of this fork.
- For better character shadows in Killzone use a memory mapping of External Host on Windows or Native Buffer on Android. Double Buffer works well but makes the shadows flicker annonyingly.

## New Screenshots

See the **[Screenshots page](./Screenshots.md)** for the games above running in Vita3K+.

[![Vita3K+ screenshots](./screenshots/KZ.jpg)](./Screenshots.md)

## Report Issues and Problems

https://github.com/nckstwrt/Vita3K-Plus/issues

## Code Changes
Check the all-enhancements branch for the all code changes

Below is the original Vita3k's README:
---

# Vita3K

[![C/C++ CI](https://github.com/Vita3K/Vita3K/actions/workflows/c-cpp.yml/badge.svg)](https://github.com/Vita3K/Vita3K/actions/workflows/c-cpp.yml)
[![Release](https://img.shields.io/github/v/release/Vita3K/Vita3K-builds?include_prereleases)](https://github.com/Vita3K/Vita3K/releases)
[![Vita3K discord server](https://img.shields.io/discord/408916678911459329?color=5865F2&label=Vita3K%20&logo=discord&logoColor=white)](https://discord.gg/6aGwQzh)

## Introduction

Vita3K is an experimental PlayStation Vita emulator for Windows, Linux, macOS and Android.

* [Website](https://vita3k.org/) (information for users)
* [Wiki](https://github.com/Vita3K/Vita3K/wiki) (information for developers)
* [Discord server](https://discord.gg/MaWhJVH) (recommended)

## Compatibility

The emulator currently runs most homebrew programs and commercial games.

- [Homebrew compatibility page](https://vita3k.org/compatibility-homebrew.html)
- [Commercial compatibility page](https://vita3k.org/compatibility.html)

## Gallery

|               **Persona 4 Golden** by Atlus                   |                     **A Rose in the Twilight** by Nippon Ichi Software                         |
| :-----------------------------------------------------------: | :--------------------------------------------------------------------------------------------: |
| ![Persona 4 Golden screenshot](./_readme/screenshots/P4G.png) | ![A Rose in the Twilight screenshot](./_readme/screenshots/A%20Rose%20in%20the%20Twilight.png) |

|                  **Alone with You** by Benjamin Rivers                     |                 **VA-11 HALL-A** by Sukeban Games                    |
| :------------------------------------------------------------------------: | :------------------------------------------------------------------: |
| ![Alone with You screenshot](./_readme/screenshots/Alone%20With%20You.png) | ![VA-11 HALL-A screenshot](./_readme/screenshots/VA-11%20HALL-A.png) |

|              **Fruit Ninja** by Halfbrick Studios                  |                **Jetpack Joyride** by Halfbrick Studios                    |
| :----------------------------------------------------------------: | :------------------------------------------------------------------------: |
| ![Fruit Ninja Screenshot](./_readme/screenshots/Fruit%20Ninja.png) | ![Jetpack Joyride Screenshot](./_readme/screenshots/Jetpack%20Joyride.png) |

## License

Vita3K is licensed under the **GPLv2** license. This is largely dictated by external dependencies, most notably Unicorn.

## Downloads

You can download the latest builds from [here](https://github.com/Vita3K/Vita3K/releases/tag/continuous).

* Windows
  * Requirements:
    * [Microsoft Visual C++ 2015-2022 Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)
* Linux
  * Arch based:
    * [vita3k-bin](https://aur.archlinux.org/packages/vita3k-bin)<sup><small>AUR</small></sup>
    * [vita3k-git](https://aur.archlinux.org/packages/vita3k-git)<sup><small>AUR</small></sup>
  * Requirements:
    * xdg-desktop-portal
* Android
    * [Adreno drivers](https://github.com/K11MCH1/AdrenoToolsDrivers/releases/)
* Others
  * [Download Artifact](https://github.com/Vita3K/Vita3K/actions?query=event%3Apush+is%3Asuccess+branch%3Amaster)
  * [Old builds](https://github.com/Vita3K/Vita3K-builds/releases)

## Building

Please see [`building.md`](./building.md).

## Running
Check our [quickstart guide](https://vita3k.org/quickstart) to make sure your computer meets the minimum requirements to run Vita3K.  
Don't forget to have your graphics driver up to date and to install the [Visual C++ 2015-2022 Redistributable](https://aka.ms/vs/17/release/VC_redist.x64.exe) if you are a Windows user.  

## Bugs and issues
The project is in an early stage, so please be mindful when opening new issues. Expect crashes, glitches, low compatibility and poor performance.

## Thanks
Thanks go out to people who offered advice or otherwise made this project possible, such as Davee, korruptor, Rinnegatamante, ScHlAuChi, Simon Kilroy, TheFlow, xerpi, xyz, Yifan Lu and many others.

## Donations
[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/vita3k)
<br>
Thank you to the supporters and to all those who support us on our [ko-fi](https://ko-fi.com/vita3K).
* Among them, those who subscribed to the Nibble Tier and upper: **j0hnnybrav0, Mored4u, TacoOblivion, Undeadbob and uplush**

## Note
The purpose of this emulator is not to enable illegal activity. You can dump games from a Vita by using [NoNpDrm](https://github.com/TheOfficialFloW/NoNpDrm) or [FAGDec](https://github.com/CelesteBlue-dev/PSVita-RE-tools/tree/master/FAGDec/build). You can get homebrew programs from [VitaDB](https://www.rinnegatamante.eu/vitadb/#/).

PlayStation, PlayStation Vita and PlayStation Network are all registered trademarks of Sony Interactive Entertainment Inc. This emulator is not related to or endorsed by Sony, or derived from confidential materials belonging to Sony.
