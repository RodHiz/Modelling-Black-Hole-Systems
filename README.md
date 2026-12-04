# Modelling Black Hole Systems

Python code that predicts how a small particle moves around a black hole. The path it follows is called a geodesic, so the code is calculating geodesics.

I did this in two parts:

1. **Summer project:** a non-rotating black hole (Schwarzschild), built up from a mass on a spring and Newtonian gravity. This was supervised by a University of Liverpool Professor, Dr. Paul Rakow.
2. **Individual project:** the same model extended to black holes that spin, carry charge, or both (Kerr, Reissner-Nordström and Kerr-Newman), plus a web app to play with it.

You can try the app without installing anything: https://rhizmeri-kerrnewman.streamlit.app/

A two-page summary of the summer project is in [docs/summer_project_summary.pdf](docs/summer_project_summary.pdf).

A longer summary of the summer project is in [docs/Computational_Modeling_of_Geodesics_for_Time_like_particles_orbiting_Black_Hole_Systems.pdf](docs/Computational_Modeling_of_Geodesics_for_Time_like_particles_orbiting_Black_Hole_Systems.pdf)

Colab notebooks for the early steps: [harmonic oscillator](https://colab.research.google.com/drive/1xvlqpfMqOnx59OJxMHgjekW3rd_MyftZ?usp=sharing), [Newtonian orbit](https://colab.research.google.com/drive/10RsNSvxDumjGO4HD2lw8fHDyAzQOlGa5?usp=sharing), [Schwarzschild orbit](https://colab.research.google.com/drive/1w6Ievq9PhwIuHyOWmgIqoFc1Dl43VR9v?usp=sharing).

## Units

Everything uses G = M = c = 1. Distances are in units of GM/c², so the event horizon of a non-rotating black hole is at r = 2.

## Part 1: Summer project (Schwarzschild)

The scripts are in `Code/` and build on each other:

| File | What it does |
|---|---|
| `spring.py` | A mass on a spring, solved with Euler, RK2, RK3 and RK4. Used to compare how fast each method drifts from the exact answer. |
| `spring_rkf45.py` | The same spring solved with an adaptive step size (Runge-Kutta-Fehlberg 4(5)). |
| `PolarNewton.py` | Newtonian orbit around a mass, in 2D, with RK4. |
| `Einstein.py` | The same orbit with the general relativity equations for a non-rotating black hole, in 2D, with RK4. |
| `schwarzschild_3D.py` | The full 3D Schwarzschild orbit, with the adaptive step size. |

**Adaptive step size.** I started with fixed-step RK4. Orbits are a bad fit for that because the particle moves fast near the black hole and slowly far away. The adaptive version works out each step twice, once with a 4th order and once with a 5th order estimate. If the two answers disagree by more than the tolerance, the step shrinks and is retried. If they agree closely, the step grows.

**Newton against Einstein.** With Newtonian gravity an orbit is a closed ellipse. With the general relativity equations the ellipse rotates a little more each lap (precession), and some starting speeds make the particle fall in.

![Newtonian orbit](images/ellipse_newton.png)

*Newtonian orbit: a closed ellipse.*

![Schwarzschild orbit](images/precessingOrbit.png)

*Schwarzschild orbit: the ellipse rotates every lap.*

![Plunging orbit](images/unstableOrbit_0.8theta.png)

*Start at r = 8 with 0.8 times the circular speed: the particle falls in.*

Circular orbits only exist beyond r = 3, and they are only stable beyond r = 6.

Colab notebooks for the early steps: [harmonic oscillator](https://colab.research.google.com/drive/1xvlqpfMqOnx59OJxMHgjekW3rd_MyftZ?usp=sharing), [Newtonian orbit](https://colab.research.google.com/drive/10RsNSvxDumjGO4HD2lw8fHDyAzQOlGa5?usp=sharing), [Schwarzschild orbit](https://colab.research.google.com/drive/1w6Ievq9PhwIuHyOWmgIqoFc1Dl43VR9v?usp=sharing).

## Part 2: Individual project (spin and charge)

One model covers four kinds of black hole. Each is the same code with different settings:

| Black hole | Spin `a` | Charge `Q_BH` |
|---|---|---|
| Schwarzschild | 0 | 0 |
| Kerr (spinning) | above 0 | 0 |
| Reissner-Nordström (charged) | 0 | above 0 |
| Kerr-Newman (spinning and charged) | above 0 | above 0 |

The particle can also carry charge `q` (+1, -1 or 0), so it can be attracted to or pushed away from a charged black hole.

The spin and charge must satisfy `a² + Q_BH² < 1`. Past that the black hole has no horizon, and the Kerr-Newman script and the app stop with an error. The outer horizon sits at `r+ = 1 + sqrt(1 - a² - Q_BH²)`.

The orbit is followed in proper time (the particle's own clock) using the adaptive step size from part 1. The code tracks energy, angular momentum and the Carter constant, which stay fixed along an orbit, and it stops the run if the particle gets within 0.05 of the outer horizon.

| File | What it does |
|---|---|
| `Code/kerr_3D.py` | Kerr black hole (charge fixed at 0). |
| `Code/kerrNewman_3D.py` | Kerr-Newman. Set `a = 0` for a charged-only black hole, or `Q_BH = 0` for Kerr. |
| `kerrNewman_app/` | Streamlit web app using the same engine. Pick the black hole type, spin, charge, starting position and speed, then see the orbit in 3D. It has a few preset orbits. |

## Running it

You need Python 3 with `numpy` and `matplotlib`.

```bash
git clone https://github.com/RodHiz/Modelling-Black-Hole-Systems.git
cd Modelling-Black-Hole-Systems
pip install numpy matplotlib
python Code/schwarzschild_3D.py
```

The starting values (radius, speed, spin, charge) are set near the top of each script, so edit them and run it again.

To run the app on your own computer:

```bash
cd kerrNewman_app
pip install -r requirements.txt
streamlit run app.py
```

## Limits

- Only particles with mass are modelled. There are no light rays, so no photon orbits.
- `schwarzschild_3D.py` has no horizon check. A particle that plunges in is not stopped at r = 2, where the equations break down.
- In the Kerr and Kerr-Newman scripts the starting energy and angular momentum come from an approximate circular orbit, then get corrected so the starting speed fits the metric. Expect small drifts in the conserved quantities over very long runs.

## Licence

MIT. See [LICENSE](LICENSE).
