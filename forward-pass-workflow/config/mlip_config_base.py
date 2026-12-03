"""Base classes for MLIP configuration."""
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod

@dataclass
class BaseMLIPConfig(ABC):
    """Base class for all MLIP model configurations."""
    
    # Common relaxation configs that appear in all models
    fmax: Optional[float] = 0.1
    steps: Optional[int] = 500
    relax_cell: Optional[bool] = True
    ase_filter: Optional[str] = "FrechetCellFilter"
    params_asefilter: Optional[dict] = None
    traj_path: Optional[str] = None
    include_obs_in_results: bool = False
    interval: Optional[int] = 1
    verbose: bool = True
    convert_to_native_types: bool = True
    
    @abstractmethod
    def get_architecture_name(self) -> str:
        """
        Get standardized architecture name.
        
        This method should be overridden by subclasses.
        """
        pass
    
    @abstractmethod
    def get_sectioned_configs(self) -> Dict[str, Dict[str, Any]]:
        """
        Get configuration sections for this model.
        
        This method should be overridden by subclasses to return a dictionary with the
        keys 'relaxer_configs', 'predict_structure_configs', 'relaxation_configs'.
        """
        # Base implementation provides the common relaxation configs
        relaxation_configs = {
            "fmax": self.fmax,
            "steps": self.steps,
            "relax_cell": self.relax_cell,
            "ase_filter": self.ase_filter,
            "params_asefilter": self.params_asefilter,
            "traj_path": self.traj_path,
            "include_obs_in_results": self.include_obs_in_results,
            "interval": self.interval,
            "verbose": self.verbose,
            "convert_to_native_types": self.convert_to_native_types
        }
        
        return {
            "relaxation_configs": relaxation_configs
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)
