"""
===============================================================================
Course: DLMDSPWP01 – Programming with Python
Term Paper / Written Assignment Complete Source Code Implementation
===============================================================================
Author: Academic Project Submission
Description:
  1. Loads 4 training functions and 50 ideal functions into SQLite database using SQLAlchemy.
  2. Selects 4 best ideal functions using Least-Squares criteria.
  3. Maps line-by-line test data points based on sqrt(2) * max_deviation criterion.
  4. Generates interactive Bokeh graph visualizations.
  5. Implements OOP design, inheritance, custom exceptions, docstrings, and unit tests.
===============================================================================
"""

import math
import os
import sys
import unittest
import pandas as pd
import numpy as np

from sqlalchemy import create_engine, Column, Float, String, Integer
from sqlalchemy.orm import declarative_base, sessionmaker

# Bokeh Visualization imports
from bokeh.plotting import figure, save, output_file
from bokeh.layouts import gridplot
from bokeh.models import ColumnDataSource, HoverTool

# =============================================================================
# 1. CUSTOM EXCEPTION CLASSES (User-defined Exception Handling)
# =============================================================================

class AssignmentBaseException(Exception):
    """Base exception class for all custom project exceptions."""
    pass

class DataValidationError(AssignmentBaseException):
    """Raised when input datasets fail structure or type validation."""
    pass

class DatabaseOperationError(AssignmentBaseException):
    """Raised when database table creation, insertion, or session fails."""
    pass

class MappingError(AssignmentBaseException):
    """Raised when errors occur during ideal function selection or test mapping."""
    pass

# =============================================================================
# 2. DATABASE MODELS (SQLAlchemy ORM Schema)
# =============================================================================

Base = declarative_base()

class TrainingData(Base):
    """Table 1: 5 columns for x-values and 4 training functions (y1..y4)."""
    __tablename__ = 'training_data'

    id = Column(Integer, primary_key=True, autoincrement=True)
    x = Column(Float, nullable=False)
    y1 = Column(Float, nullable=False)
    y2 = Column(Float, nullable=False)
    y3 = Column(Float, nullable=False)
    y4 = Column(Float, nullable=False)

def create_ideal_model():
    """Table 2: Dynamic ORM class creation for 51 columns (x and y1..y50)."""
    attributes = {
        '__tablename__': 'ideal_functions',
        'id': Column(Integer, primary_key=True, autoincrement=True),
        'x': Column(Float, nullable=False)
    }
    for i in range(1, 51):
        attributes[f'y{i}'] = Column(Float, nullable=True)

    return type('IdealFunctions', (Base,), attributes)

IdealFunctions = create_ideal_model()

class TestResults(Base):
    """Table 3: 4 columns for mapped test points (x, y, delta_y, ideal_function)."""
    __tablename__ = 'test_results'

    id = Column(Integer, primary_key=True, autoincrement=True)
    x = Column(Float, nullable=False)
    y = Column(Float, nullable=False)
    delta_y = Column(Float, nullable=False)
    ideal_function = Column(String(50), nullable=True)

# =============================================================================
# 3. OOP ARCHITECTURE WITH INHERITANCE
# =============================================================================



class BaseDataHandler:
    """
    Base Class providing database connectivity and data validation utilities.
    """
    def __init__(self, db_url: str = "sqlite:///assignment.db"):
        self.db_url = db_url
        try:
            self.engine = create_engine(self.db_url, echo=False)
            Base.metadata.create_all(self.engine)
            self.Session = sessionmaker(bind=self.engine)
        except Exception as e:
            raise DatabaseOperationError(f"Failed to initialize SQLite database engine: {e}")

    def validate_dataframe(self, df: pd.DataFrame, expected_columns: list):
        """Validates DataFrame completeness and required columns."""
        if df.empty:
            raise DataValidationError("Input dataset is empty.")
        for col in expected_columns:
            if col not in df.columns:
                raise DataValidationError(f"Missing required column '{col}' in input data.")

class DatasetProcessor(BaseDataHandler):
    """
    Child Class inheriting from BaseDataHandler.
    Manages CSV loading, SQLite insertion, Least-Squares fitting, and test mapping.
    """
    def __init__(self, db_url: str = "sqlite:///assignment.db"):
        super().__init__(db_url)
        self.best_ideal_functions = {}  # Maps train_col -> ideal_col
        self.max_deviations = {}        # Maps train_col -> max_deviation
        self.ideal_df = None
        self.train_df = None

    def load_training_data(self, csv_path: str) -> pd.DataFrame:
        """Loads 4 training functions from CSV into SQLite table 'training_data'."""
        try:
            df = pd.read_csv(csv_path)
            self.validate_dataframe(df, ['x', 'y1', 'y2', 'y3', 'y4'])
            self.train_df = df
            df.to_sql('training_data', con=self.engine, if_exists='replace', index=False)
            return df
        except DataValidationError:
            raise
        except Exception as e:
            raise DatabaseOperationError(f"Error loading training data: {e}")

    def load_ideal_functions(self, csv_path: str) -> pd.DataFrame:
        """Loads 50 ideal functions from CSV into SQLite table 'ideal_functions'."""
        try:
            df = pd.read_csv(csv_path)
            expected_cols = ['x'] + [f'y{i}' for i in range(1, 51)]
            self.validate_dataframe(df, expected_cols)
            self.ideal_df = df
            df.to_sql('ideal_functions', con=self.engine, if_exists='replace', index=False)
            return df
        except DataValidationError:
            raise
        except Exception as e:
            raise DatabaseOperationError(f"Error loading ideal functions: {e}")

    def find_best_ideal_functions(self) -> dict:
        """
        Executes Least-Squares criterion to select 4 ideal functions
        minimizing sum of squared deviations from training datasets.
        """
        if self.train_df is None or self.ideal_df is None:
            raise MappingError("Datasets must be loaded before running model selection.")

        train_cols = ['y1', 'y2', 'y3', 'y4']
        ideal_cols = [f'y{i}' for i in range(1, 51)]

        for t_col in train_cols:
            best_func = None
            min_sse = float('inf')
            max_dev = 0.0

            for i_col in ideal_cols:
                deviations = self.train_df[t_col] - self.ideal_df[i_col]
                sse = np.sum(deviations ** 2)

                if sse < min_sse:
                    min_sse = sse
                    best_func = i_col
                    max_dev = np.max(np.abs(deviations))

            self.best_ideal_functions[t_col] = best_func
            self.max_deviations[t_col] = max_dev

        return self.best_ideal_functions



    def process_and_save_test_data(self, test_csv_path: str) -> pd.DataFrame:
        """
        Loads test dataset line-by-line, maps points to ideal functions based on
        sqrt(2) * max_deviation criterion, and saves output to 'test_results' SQLite table.
        """
        if not self.best_ideal_functions:
            raise MappingError("Best ideal functions must be identified prior to test dataset mapping.")

        try:
            test_df = pd.read_csv(test_csv_path)
            self.validate_dataframe(test_df, ['x', 'y'])
        except DataValidationError:
            raise
        except Exception as e:
            raise DataValidationError(f"Invalid test CSV format: {e}")

        results = []
        session = self.Session()

        try:
            session.query(TestResults).delete()
            session.commit()

            for _, row in test_df.iterrows():
                x_val = row['x']
                y_val = row['y']

                ideal_row = self.ideal_df[self.ideal_df['x'] == x_val]
                if ideal_row.empty:
                    continue

                best_mapping_func = None
                min_delta = float('inf')

                for t_col, ideal_func_name in self.best_ideal_functions.items():
                    ideal_y = ideal_row[ideal_func_name].values[0]
                    delta_y = abs(y_val - ideal_y)
                    allowed_threshold = self.max_deviations[t_col] * math.sqrt(2)

                    if delta_y <= allowed_threshold:
                        if delta_y < min_delta:
                            min_delta = delta_y
                            best_mapping_func = ideal_func_name

                record = TestResults(
                    x=float(x_val),
                    y=float(y_val),
                    delta_y=float(min_delta if best_mapping_func else 0.0),
                    ideal_function=best_mapping_func if best_mapping_func else "None"
                )
                session.add(record)
                results.append({
                    'x': x_val,
                    'y': y_val,
                    'delta_y': min_delta if best_mapping_func else 0.0,
                    'ideal_function': best_mapping_func if best_mapping_func else "None"
                })

            session.commit()
            return pd.DataFrame(results)
        except Exception as e:
            session.rollback()
            raise DatabaseOperationError(f"Failed to process test results: {e}")
        finally:
            session.close()

# =============================================================================
# 4. VISUALIZATION MODULE (Bokeh Graphs)
# =============================================================================

def create_bokeh_visualization(train_df: pd.DataFrame, ideal_df: pd.DataFrame,
                               best_ideals: dict, test_results_df: pd.DataFrame,
                               output_path: str = "visualization.html"):
    """
    Generates Bokeh plots showing training data, ideal functions, test mappings, and deviations.
    """
    output_file(output_path, title="DLMDSPWP01 Assignment Visualization")

    p1 = figure(title="Training Functions vs Chosen Ideal Functions", x_axis_label='X', y_axis_label='Y', width=800, height=400)
    colors = ['navy', 'crimson', 'forestgreen', 'darkorange']

    for idx, (t_col, i_col) in enumerate(best_ideals.items()):
        color = colors[idx % len(colors)]
        p1.scatter(train_df['x'], train_df[t_col], size=6, color=color, alpha=0.5, legend_label=f'Train {t_col}')
        p1.line(ideal_df['x'], ideal_df[i_col], line_width=2, color=color, legend_label=f'Ideal {i_col} ({t_col})')

    p1.legend.click_policy = "hide"
    p1.add_tools(HoverTool(tooltips=[("X", "@x"), ("Y", "@y")]))
    p2 = figure(title="Test Dataset Mapping and Deviations", x_axis_label='X', y_axis_label='Y', width=800, height=400)

    mapped_test = test_results_df[test_results_df['ideal_function'] != "None"]
    unmapped_test = test_results_df[test_results_df['ideal_function'] == "None"]



    if not mapped_test.empty:
        p2.scatter('x', 'y', size=8, color='green', marker='triangle', source=ColumnDataSource(mapped_test), legend_label='Mapped Test Points')

    if not unmapped_test.empty:
        p2.scatter('x', 'y', size=8, color='red', marker='circle', source=ColumnDataSource(unmapped_test), legend_label='Unmapped Test Points')

    p2.add_tools(HoverTool(tooltips=[("X", "@x"), ("Y", "@y"), ("Delta Y", "@delta_y"), ("Ideal Function", "@ideal_function")]))
    p2.legend.click_policy = "hide"

    grid = gridplot([[p1], [p2]])
    save(grid)
    print(f"Bokeh graphical visualization successfully output to '{output_path}'.")

# =============================================================================
# 5. SAMPLE DATA GENERATOR HELPER
# =============================================================================

def generate_sample_csv_data():
    """Generates synthetic sample train.csv, ideal.csv, test.csv for immediate execution."""
    x = np.linspace(-20, 20, 100)
    ideal_dict = {'x': x}
    for i in range(1, 51):
        if i == 1:
            ideal_dict[f'y{i}'] = np.sin(x)
        elif i == 2:
            ideal_dict[f'y{i}'] = np.cos(x)
        elif i == 3:
            ideal_dict[f'y{i}'] = 2 * x + 1
        elif i == 4:
            ideal_dict[f'y{i}'] = x**2
        else:
            ideal_dict[f'y{i}'] = np.sin(x * i / 10.0) + (i * 0.1)

    pd.DataFrame(ideal_dict).to_csv('ideal.csv', index=False)

    pd.DataFrame({
        'x': x,
        'y1': np.sin(x) + np.random.normal(0, 0.05, len(x)),
        'y2': np.cos(x) + np.random.normal(0, 0.05, len(x)),
        'y3': 2 * x + 1 + np.random.normal(0, 0.05, len(x)),
        'y4': x**2 + np.random.normal(0, 0.05, len(x))
    }).to_csv('train.csv', index=False)

    np.random.seed(42)
    test_x = np.random.choice(x, 20)
    test_y = np.sin(test_x) + np.random.normal(0, 0.02, 20)
    pd.DataFrame({'x': test_x, 'y': test_y}).to_csv('test.csv', index=False)
    print("Sample CSV datasets ('train.csv', 'ideal.csv', 'test.csv') created for testing.")

# =============================================================================
# 6. UNIT TESTING SUITE
# =============================================================================

class TestDLMDSPWP01Pipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        generate_sample_csv_data()
        cls.db_name = "test_run.db"
        cls.processor = DatasetProcessor(db_url=f"sqlite:///{cls.db_name}")

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.db_name):
            os.remove(cls.db_name)

    def test_01_load_training_and_ideal(self):
        train_df = self.processor.load_training_data('train.csv')
        self.assertEqual(len(train_df.columns), 5)
        ideal_df = self.processor.load_ideal_functions('ideal.csv')
        self.assertEqual(len(ideal_df.columns), 51)

    def test_02_least_squares_selection(self):
        best_funcs = self.processor.find_best_ideal_functions()
        self.assertEqual(len(best_funcs), 4)

    def test_03_test_data_mapping(self):
        res_df = self.processor.process_and_save_test_data('test.csv')
        self.assertFalse(res_df.empty)
        self.assertIn('delta_y', res_df.columns)

    def test_04_validation_error(self):
        pd.DataFrame({'wrong_col': [1, 2, 3]}).to_csv('bad.csv', index=False)
        with self.assertRaises(DataValidationError):
            self.processor.load_training_data('bad.csv')
        if os.path.exists('bad.csv'):
            os.remove('bad.csv')

# =============================================================================
# 7. MAIN ENTRY POINT
# =============================================================================

def main():
    print("=" * 70)
    print(" DLMDSPWP01 - Python Programming Term Paper Implementation")
    print("=" * 70)

    # Check for CSV files
    if not (os.path.exists('train.csv') and os.path.exists('ideal.csv') and os.path.exists('test.csv')):
        print("\n[!] CSV files not found. Creating sample datasets...")
        generate_sample_csv_data()



    # Step 1: Database Initialization
    print("\n[Step 1] Initializing SQLite Database (assignment.db) & SQLAlchemy Models...")
    processor = DatasetProcessor(db_url="sqlite:///assignment.db")

    # Step 2: Load Data into SQLite
    print("\n[Step 2] Loading Data into SQLite Tables ('training_data', 'ideal_functions')...")
    train_df = processor.load_training_data('train.csv')
    ideal_df = processor.load_ideal_functions('ideal.csv')

    # Step 3: Run Least-Squares Selection
    print("\n[Step 3] Running Least-Squares Algorithm to Select 4 Ideal Functions...")
    best_ideals = processor.find_best_ideal_functions()
    for t_col, i_col in best_ideals.items():
        max_dev = processor.max_deviations[t_col]
        print(f"  -> {t_col} matched with Ideal Function {i_col} (Max Deviation: {max_dev:.4f}, Threshold: {max_dev * math.sqrt(2):.4f})")

    # Step 4: Map Test Dataset
    print("\n[Step 4] Line-by-line Test Dataset Mapping & Storing into 'test_results' Table...")
    test_results_df = processor.process_and_save_test_data('test.csv')
    mapped_count = len(test_results_df[test_results_df['ideal_function'] != "None"])
    print(f"  -> Successfully mapped {mapped_count}/{len(test_results_df)} test data points.")

    # Step 5: Bokeh Visualization
    print("\n[Step 5] Creating Bokeh Interactive Graphical Visualization...")
    create_bokeh_visualization(train_df, ideal_df, best_ideals, test_results_df, "visualization.html")

    # Step 6: Execute Unit Tests
    print("\n[Step 6] Running Automated Unit Tests...")
    suite = unittest.TestLoader().loadTestsFromTestCase(TestDLMDSPWP01Pipeline)
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)

    print("\n[OK] Project execution finished successfully!")
    print("=" * 70)

if __name__ == '__main__':
    main()
