"""
Student Performance Prediction using Bayesian Belief Network
============================================================
This module implements a BBN model to predict student performance (Pass/Fail)
based on academic and behavioral factors.

Network Structure:
- Root Nodes: Study Hours, Attendance, Sleep Quality
- Intermediate Nodes: Assignment Score, Class Participation, Concentration  
- Target Node: Final Result (Pass/Fail)
"""

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
import networkx as nx
import matplotlib.pyplot as plt
from pyvis.network import Network
import os


class StudentPerformanceBBN:
    """
    Bayesian Belief Network for predicting student performance.
    
    The network models causal relationships between:
    - Study habits (Study Hours)
    - Academic engagement (Attendance, Class Participation)
    - Health factors (Sleep Quality, Concentration)
    - Performance metrics (Assignment Score, Final Result)
    """
    
    def __init__(self):
        self.model = None
        self.inference = None
        self._build_network()
        self._define_cpds()
        self._setup_inference()
    
    def _build_network(self):
        """
        Build the Bayesian Network structure.
        
        Network edges represent causal relationships:
        - Study Hours -> Assignment Score (more study = better assignments)
        - Attendance -> Assignment Score (understanding course material)
        - Attendance -> Class Participation (presence enables participation)
        - Sleep Quality -> Concentration (rest affects focus)
        - Concentration -> Assignment Score (focus improves work quality)
        - Assignment Score -> Final Result (assignments contribute to grade)
        - Class Participation -> Final Result (engagement aids learning)
        - Concentration -> Final Result (focus helps during exams)
        """
        self.model = DiscreteBayesianNetwork([
            ('StudyHours', 'AssignmentScore'),
            ('Attendance', 'AssignmentScore'),
            ('Attendance', 'ClassParticipation'),
            ('SleepQuality', 'Concentration'),
            ('Concentration', 'AssignmentScore'),
            ('AssignmentScore', 'FinalResult'),
            ('ClassParticipation', 'FinalResult'),
            ('Concentration', 'FinalResult')
        ])
    
    def _define_cpds(self):
        """
        Define Conditional Probability Distributions (CPDs) for all nodes.
        
        All probabilities are justified based on educational research and
        logical reasoning about student performance factors.
        """
        
        # =====================================================================
        # ROOT NODES (Prior Probabilities)
        # =====================================================================
        
        # CPD for Study Hours
        # States: 0=Low (0-5 hrs/week), 1=Medium (5-15 hrs/week), 2=High (15+ hrs/week)
        # Justification: Most students study a moderate amount, fewer at extremes
        cpd_study_hours = TabularCPD(
            variable='StudyHours',
            variable_card=3,
            values=[[0.30], [0.50], [0.20]],  # Low, Medium, High
            state_names={'StudyHours': ['Low', 'Medium', 'High']}
        )
        
        # CPD for Attendance
        # States: 0=Low (<60%), 1=Medium (60-85%), 2=High (>85%)
        # Justification: Majority of students maintain moderate-high attendance
        cpd_attendance = TabularCPD(
            variable='Attendance',
            variable_card=3,
            values=[[0.20], [0.50], [0.30]],  # Low, Medium, High
            state_names={'Attendance': ['Low', 'Medium', 'High']}
        )
        
        # CPD for Sleep Quality
        # States: 0=Poor, 1=Good
        # Justification: Many students struggle with sleep, but majority manage adequately
        cpd_sleep_quality = TabularCPD(
            variable='SleepQuality',
            variable_card=2,
            values=[[0.40], [0.60]],  # Poor, Good
            state_names={'SleepQuality': ['Poor', 'Good']}
        )
        
        # =====================================================================
        # INTERMEDIATE NODES (Conditional Probabilities)
        # =====================================================================
        
        # CPD for Concentration (depends on Sleep Quality)
        # Good sleep significantly improves concentration ability
        # P(Concentration | SleepQuality)
        cpd_concentration = TabularCPD(
            variable='Concentration',
            variable_card=2,
            values=[
                # Sleep:  Poor   Good
                [0.75,    0.25],  # Poor concentration
                [0.25,    0.75]   # Good concentration
            ],
            evidence=['SleepQuality'],
            evidence_card=[2],
            state_names={
                'Concentration': ['Poor', 'Good'],
                'SleepQuality': ['Poor', 'Good']
            }
        )
        
        # CPD for Class Participation (depends on Attendance)
        # Students who attend more are more likely to participate
        # P(ClassParticipation | Attendance)
        cpd_class_participation = TabularCPD(
            variable='ClassParticipation',
            variable_card=2,
            values=[
                # Attend: Low    Med    High
                [0.85,    0.50,   0.20],  # Low participation
                [0.15,    0.50,   0.80]   # High participation
            ],
            evidence=['Attendance'],
            evidence_card=[3],
            state_names={
                'ClassParticipation': ['Low', 'High'],
                'Attendance': ['Low', 'Medium', 'High']
            }
        )
        
        # CPD for Assignment Score (depends on Study Hours, Attendance, Concentration)
        # This is the most complex CPD with 3 parents (3 x 3 x 2 = 18 configurations)
        # P(AssignmentScore | StudyHours, Attendance, Concentration)
        cpd_assignment_score = TabularCPD(
            variable='AssignmentScore',
            variable_card=2,
            values=[
                # Study:  L     L     L     L     L     L     M     M     M     M     M     M     H     H     H     H     H     H
                # Attend: L     L     M     M     H     H     L     L     M     M     H     H     L     L     M     M     H     H
                # Conc:   P     G     P     G     P     G     P     G     P     G     P     G     P     G     P     G     P     G
                [0.90,  0.75,  0.80,  0.60,  0.70,  0.45,  0.70,  0.50,  0.55,  0.35,  0.40,  0.20,  0.50,  0.30,  0.35,  0.15,  0.20,  0.05],  # Low score
                [0.10,  0.25,  0.20,  0.40,  0.30,  0.55,  0.30,  0.50,  0.45,  0.65,  0.60,  0.80,  0.50,  0.70,  0.65,  0.85,  0.80,  0.95]   # High score
            ],
            evidence=['StudyHours', 'Attendance', 'Concentration'],
            evidence_card=[3, 3, 2],
            state_names={
                'AssignmentScore': ['Low', 'High'],
                'StudyHours': ['Low', 'Medium', 'High'],
                'Attendance': ['Low', 'Medium', 'High'],
                'Concentration': ['Poor', 'Good']
            }
        )
        
        # CPD for Final Result (depends on Assignment Score, Class Participation, Concentration)
        # P(FinalResult | AssignmentScore, ClassParticipation, Concentration)
        cpd_final_result = TabularCPD(
            variable='FinalResult',
            variable_card=2,
            values=[
                # Assign: L     L     L     L     H     H     H     H
                # Part:   L     L     H     H     L     L     H     H
                # Conc:   P     G     P     G     P     G     P     G
                [0.95,  0.80,  0.85,  0.65,  0.60,  0.35,  0.40,  0.10],  # Fail
                [0.05,  0.20,  0.15,  0.35,  0.40,  0.65,  0.60,  0.90]   # Pass
            ],
            evidence=['AssignmentScore', 'ClassParticipation', 'Concentration'],
            evidence_card=[2, 2, 2],
            state_names={
                'FinalResult': ['Fail', 'Pass'],
                'AssignmentScore': ['Low', 'High'],
                'ClassParticipation': ['Low', 'High'],
                'Concentration': ['Poor', 'Good']
            }
        )
        
        # Add all CPDs to the model
        self.model.add_cpds(
            cpd_study_hours,
            cpd_attendance,
            cpd_sleep_quality,
            cpd_concentration,
            cpd_class_participation,
            cpd_assignment_score,
            cpd_final_result
        )
        
        # Validate the model
        assert self.model.check_model(), "Model validation failed!"
    
    def _setup_inference(self):
        """Initialize the inference engine."""
        self.inference = VariableElimination(self.model)
    
    def predict(self, evidence: dict) -> dict:
        """
        Predict the probability of Pass/Fail given evidence.
        
        Args:
            evidence: Dictionary of observed variables and their states.
                     Example: {'StudyHours': 'High', 'Attendance': 'Medium'}
        
        Returns:
            Dictionary with probabilities for each outcome.
        """
        result = self.inference.query(variables=['FinalResult'], evidence=evidence)
        probs = result.values
        return {
            'Fail': float(probs[0]),
            'Pass': float(probs[1])
        }
    
    def predict_all_variables(self, evidence: dict) -> dict:
        """
        Predict probabilities for all unobserved variables given evidence.
        
        Args:
            evidence: Dictionary of observed variables and their states.
        
        Returns:
            Dictionary with probabilities for each unobserved variable.
        """
        all_vars = ['StudyHours', 'Attendance', 'SleepQuality', 
                    'Concentration', 'ClassParticipation', 
                    'AssignmentScore', 'FinalResult']
        
        results = {}
        for var in all_vars:
            if var not in evidence:
                result = self.inference.query(variables=[var], evidence=evidence)
                state_names = self.model.get_cpds(var).state_names[var]
                results[var] = {state: float(result.values[i]) 
                               for i, state in enumerate(state_names)}
        
        return results
    
    def get_cpd_table(self, variable: str) -> str:
        """Get the CPD table for a variable as a formatted string."""
        cpd = self.model.get_cpds(variable)
        return str(cpd)
    
    def get_all_cpds(self) -> dict:
        """Get all CPD tables."""
        cpds = {}
        for cpd in self.model.get_cpds():
            cpds[cpd.variable] = str(cpd)
        return cpds
    
    def get_network_structure(self):
        """Get the network structure for visualization."""
        return list(self.model.edges())
    
    def visualize_network(self, save_path: str = None):
        """
        Create a visualization of the BBN structure.
        
        Args:
            save_path: Optional path to save the figure.
        
        Returns:
            matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        G = nx.DiGraph(self.model.edges())
        
        # Define node positions for a clear layout
        pos = {
            'StudyHours': (0, 2),
            'Attendance': (2, 2),
            'SleepQuality': (4, 2),
            'AssignmentScore': (1, 1),
            'ClassParticipation': (2, 0.5),
            'Concentration': (3, 1),
            'FinalResult': (2, -0.5)
        }
        
        # Define node colors by type
        node_colors = []
        for node in G.nodes():
            if node in ['StudyHours', 'Attendance', 'SleepQuality']:
                node_colors.append('#3498db')  # Blue for root nodes
            elif node == 'FinalResult':
                node_colors.append('#e74c3c')  # Red for target
            else:
                node_colors.append('#2ecc71')  # Green for intermediate
        
        nx.draw(G, pos, ax=ax, with_labels=True, node_color=node_colors,
                node_size=3000, font_size=9, font_weight='bold',
                arrows=True, arrowsize=20, edge_color='#7f8c8d',
                connectionstyle='arc3,rad=0.1')
        
        ax.set_title('Student Performance Bayesian Belief Network', fontsize=14, fontweight='bold')
        
        # Add legend
        legend_elements = [
            plt.scatter([], [], c='#3498db', s=100, label='Root Nodes (Evidence)'),
            plt.scatter([], [], c='#2ecc71', s=100, label='Intermediate Nodes'),
            plt.scatter([], [], c='#e74c3c', s=100, label='Target Node (Prediction)')
        ]
        ax.legend(handles=legend_elements, loc='upper left')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def create_interactive_network(self, save_path: str = "network.html"):
        """
        Create an interactive network visualization using pyvis.
        
        Args:
            save_path: Path to save the HTML file.
        
        Returns:
            Path to the saved HTML file.
        """
        net = Network(height="500px", width="100%", directed=True, 
                      bgcolor="#ffffff", font_color="black")
        
        # Add nodes with different colors based on type
        node_types = {
            'StudyHours': ('root', '#3498db', 'Study Hours\n(Low/Medium/High)'),
            'Attendance': ('root', '#3498db', 'Attendance\n(Low/Medium/High)'),
            'SleepQuality': ('root', '#3498db', 'Sleep Quality\n(Poor/Good)'),
            'Concentration': ('intermediate', '#2ecc71', 'Concentration\n(Poor/Good)'),
            'ClassParticipation': ('intermediate', '#2ecc71', 'Class Participation\n(Low/High)'),
            'AssignmentScore': ('intermediate', '#2ecc71', 'Assignment Score\n(Low/High)'),
            'FinalResult': ('target', '#e74c3c', 'Final Result\n(Fail/Pass)')
        }
        
        for node, (ntype, color, title) in node_types.items():
            net.add_node(node, label=node, color=color, title=title, 
                        size=30, font={'size': 14, 'face': 'arial'})
        
        # Add edges
        for edge in self.model.edges():
            net.add_edge(edge[0], edge[1], arrows='to', color='#7f8c8d')
        
        # Configure physics for better layout
        net.set_options("""
        var options = {
          "nodes": {
            "borderWidth": 2,
            "shadow": true
          },
          "edges": {
            "color": {
              "inherit": false
            },
            "smooth": {
              "type": "curvedCW",
              "roundness": 0.2
            }
          },
          "physics": {
            "enabled": true,
            "hierarchicalRepulsion": {
              "centralGravity": 0.0,
              "springLength": 150,
              "springConstant": 0.01,
              "nodeDistance": 200
            },
            "solver": "hierarchicalRepulsion"
          },
          "layout": {
            "hierarchical": {
              "enabled": true,
              "direction": "UD",
              "sortMethod": "directed",
              "levelSeparation": 150
            }
          }
        }
        """)
        
        net.save_graph(save_path)
        return save_path


def run_example_queries():
    """
    Run example queries to demonstrate the BBN functionality.
    These examples can be used for documentation and testing.
    """
    bbn = StudentPerformanceBBN()
    
    print("=" * 60)
    print("Student Performance BBN - Example Queries")
    print("=" * 60)
    
    # Query 1: No evidence (prior probability)
    print("\nQuery 1: What is the prior probability of passing?")
    result = bbn.predict({})
    print(f"  P(Pass) = {result['Pass']:.4f}")
    print(f"  P(Fail) = {result['Fail']:.4f}")
    
    # Query 2: High study hours
    print("\nQuery 2: If a student studies many hours, what's the probability of passing?")
    result = bbn.predict({'StudyHours': 'High'})
    print(f"  Evidence: StudyHours = High")
    print(f"  P(Pass | StudyHours=High) = {result['Pass']:.4f}")
    
    # Query 3: Low attendance
    print("\nQuery 3: If a student has low attendance, what's the probability of passing?")
    result = bbn.predict({'Attendance': 'Low'})
    print(f"  Evidence: Attendance = Low")
    print(f"  P(Pass | Attendance=Low) = {result['Pass']:.4f}")
    
    # Query 4: Good sleep quality
    print("\nQuery 4: If a student has good sleep quality, what's the probability of passing?")
    result = bbn.predict({'SleepQuality': 'Good'})
    print(f"  Evidence: SleepQuality = Good")
    print(f"  P(Pass | SleepQuality=Good) = {result['Pass']:.4f}")
    
    # Query 5: Combined evidence - ideal student
    print("\nQuery 5: Ideal student (High Study, High Attendance, Good Sleep)?")
    result = bbn.predict({
        'StudyHours': 'High',
        'Attendance': 'High',
        'SleepQuality': 'Good'
    })
    print(f"  Evidence: StudyHours=High, Attendance=High, SleepQuality=Good")
    print(f"  P(Pass) = {result['Pass']:.4f}")
    
    # Query 6: Struggling student
    print("\nQuery 6: Struggling student (Low Study, Low Attendance, Poor Sleep)?")
    result = bbn.predict({
        'StudyHours': 'Low',
        'Attendance': 'Low',
        'SleepQuality': 'Poor'
    })
    print(f"  Evidence: StudyHours=Low, Attendance=Low, SleepQuality=Poor")
    print(f"  P(Pass) = {result['Pass']:.4f}")
    
    return bbn


if __name__ == "__main__":
    bbn = run_example_queries()
    
    # Save network visualization
    print("\n" + "=" * 60)
    print("Saving network visualizations...")
    bbn.visualize_network("network_static.png")
    bbn.create_interactive_network("network_interactive.html")
    print("Done! Check network_static.png and network_interactive.html")
