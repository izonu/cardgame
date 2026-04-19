# Crash Optimizer: Gamifying the Secretary Problem

## Presentation Script (Estimated Time: 2m 45s)

### Slide 1: Title - Crash Optimizer (0:00 - 0:15)
**Visual:** Project logo or a screenshot of the landing page.
**Script:** 
"Welcome to Crash Optimizer. This project explores the intersection of classic probability theory and modern reinforcement learning through the lens of a high-stakes Mars survival game."

### Slide 2: The Secretary Problem (0:15 - 0:45)
**Visual:** A diagram of the 1/e stopping rule.
**Script:** 
"At its heart is the 'Secretary Problem'—a classic puzzle in optimal stopping. You see a sequence of options one by one; once you pass one, you can't go back. 
Mathematically, the optimal strategy for a large number of candidates is to skip the first 37% and then take the next best one. But what happens when the candidates aren't just ranks, but scores? And what if you *could* go back, for a price?"

### Slide 3: Gamification: Survival on Mars (0:45 - 1:20)
**Visual:** Screenshot of the gameplay UI (craters, scores, energy bar).
**Script:** 
"We gamified this as a Mars crash landing. You have 50 craters ahead of you. Each has a score from a hidden distribution. You can skip craters to find a better one, but if you skip too many, you hit the impassable mountain.
The twist: **Energy**. Skipping craters gives you a chance to recharge. This energy allows you to spend 'fuel' to fly back to a crater you've already passed. It transforms a one-way decision into a strategic resource management problem."

### Slide 4: The Neural Network (1:20 - 1:50)
**Visual:** Neural network architecture diagram (Actor-Critic/PPO).
**Script:** 
"To find the limit of performance, we trained an AI using Proximal Policy Optimization (PPO). 
The AI observes the current score, its energy levels, the history of passed craters, and the distance to the mountain. It learned not just when to stop, but when to 'save' a high-score crater in memory and fly back to it later if nothing better appeared."

### Slide 5: Performance Benchmarks (1:50 - 2:30)
**Visual:** Bar chart: Human (~75%) vs. AI (~92%) vs. Theoretical Maximum (100%).
**Script:** 
"How do we measure success? We compare results to the 'Theoretical Maximum'—the absolute best possible score if you had perfect foresight of every crater on the map.
While human players often struggle to balance the 'energy' cost versus the reward, our AI consistently hits over 90% of the theoretical max. It develops a sophisticated stopping rule that far outperforms the simple 1/e strategy."

### Slide 6: Gameplay Video (2:30 - 3:00)
**Visual:** [Video of CLI or Web Gameplay]
**Script:** 
"Now, let's look at the Optimizer in action. Watch as it navigates the craters, manages its energy, and executes a perfect emergency landing."

---

## Technical Highlights for Q&A
- **Algorithm:** PPO (Proximal Policy Optimization) with Actor-Critic.
- **Environment:** Custom Gymnasium-like environment (`CrashEnv`).
- **Distribution:** Gaussian-distributed crater scores.
- **Benchmark:** `max(craters) + (max_energy * energy_bonus)`.

## Comparison Data (Typical Results)
| Player | Average Score (% of Max Possible) |
| :--- | :--- |
| **Random Action** | ~35% |
| **Greedy (Take first > Mean)** | ~65% |
| **Optimal Secretary (1/e Rule)** | ~81% |
| **Human (Average)** | ~74% |
| **Trained AI (PPO)** | **92% - 94%** |
| **Theoretical Limit** | 100% |
