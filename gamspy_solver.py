"""
Gamspy Solver for Crash Optimizer.
Provides a modular way to calculate the theoretical maximum score 
using Mixed Integer Programming (MIP) without conflicting with core logic.
"""
import io
import pandas as pd
from gamspy import Container, Set, Parameter, Variable, Equation, Model, Sense, Sum

def solve_optimal_score(
    craters: list[int],
    starting_energy: int,
    max_energy: int,
    interval: int,
    bonus: int
) -> float:
    """
    Calculates the theoretical maximum score using a GAMSPy MIP model.
    It finds the optimal crater to land on, assuming the best-case scenario
    for energy gains up to that crater.
    """
    # 1. Pre-calculate the maximum potential energy at each crater
    energy_levels = []
    curr_e = starting_energy
    for i in range(len(craters)):
        energy_levels.append(curr_e)
        if (i + 1) % interval == 0:
            curr_e = min(max_energy, curr_e + 1)
            
    # 2. Setup the GAMSPy Container
    m = Container()
    
    # 3. Sets and Parameters
    craters_idx = [str(idx) for idx in range(len(craters))]
    i = Set(m, name="i", records=craters_idx, description="Crater indices")
    
    c_df = pd.DataFrame({"i": craters_idx, "value": craters})
    c = Parameter(m, name="c", domain=[i], records=c_df, description="Score at crater i")
    
    e_df = pd.DataFrame({"i": craters_idx, "value": energy_levels})
    e = Parameter(m, name="e", domain=[i], records=e_df, description="Max energy at crater i")
    
    b = Parameter(m, name="b", records=bonus, description="Energy bonus per unit")
    
    # 4. Variables
    x = Variable(m, name="x", domain=[i], type="Binary", description="Land at crater i")
    z = Variable(m, name="z", type="Free", description="Objective value (total score)")
    
    # 5. Equations
    obj_eq = Equation(m, name="obj_eq", type="regular")
    obj_eq[...] = z == Sum(i, x[i] * (c[i] + e[i] * b))
    
    one_land_eq = Equation(m, name="one_land_eq", type="regular")
    one_land_eq[...] = Sum(i, x[i]) == 1
    
    # 6. Model definition and quietly solving
    crash_model = Model(
        m, 
        name="crash_model", 
        equations=[obj_eq, one_land_eq], 
        problem="MIP", 
        sense=Sense.MAX,
        objective=z
    )
    dummy_out = io.StringIO()
    crash_model.solve(output=dummy_out)
    
    # 7. Extract the result safely
    if z.records is not None and not z.records.empty:
        return float(z.records["level"].iloc[0])
    return 0.0