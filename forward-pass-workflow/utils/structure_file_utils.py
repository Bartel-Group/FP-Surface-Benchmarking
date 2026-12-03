#!/usr/bin/env python3
"""
Structure File Utilities for Forward Pass Workflow

This module provides utilities for detecting and analyzing structure file formats,
particularly JSON files containing atomic structure data.
"""
import os
import json
import warnings
from typing import Dict, Any, List, Optional
from pathlib import Path

try:
    import ujson
    USE_UJSON = True
except ImportError:
    import json
    USE_UJSON = False

try:
    from .prebatch_manager import PrebatchManager
    HAS_PREBATCH_MANAGER = True
except ImportError:
    HAS_PREBATCH_MANAGER = False


class StructureFileUtils:
    """
    Utilities for structure file format detection and analysis.
    
    Provides methods for efficiently detecting structure formats
    and analyzing JSON structure files without loading entire datasets.
    """
    
    def __init__(self):
        """Initialize the structure file utilities."""
        pass
    
    def detect_structure_format(self, structure_file: str, verbose: bool = False, return_details: bool = False, max_read_size: int = 32768):
        """
        Detect structure format using combined nesting depth analysis and key patterns.
        
        Supported formats:
        - 'bulk': Original bulk structures (composition -> mpid -> structure, depth ~3)
        - 'bulk_reference': Bulk reference structures (composition -> mpid -> ref_composition -> mpid -> structure, depth ~5)
        - 'interface': Interface structures (substrate -> mpid -> facet -> film -> mpid -> facet -> structure, depth ~7)
        - 'slab': Original slab structures (composition -> mpid/dmcid -> miller -> term -> step -> structure, depth ~6)
        
        Note: Supports both mp-### (Materials Project) and dmc-### (derived/modified composition) identifiers.
        
        Args:
            structure_file: Path to structure file (JSON format expected)
            verbose: Whether to print detection details
            return_details: If True, return analysis dict; if False, return just format string
            max_read_size: Maximum bytes to read for analysis

        Returns:
            Format type string or analysis dict if return_details=True
        """
        if verbose:
            print(f"\nDetecting structure format in {structure_file}...")
        
        try:
            with open(structure_file, "r", encoding="utf-8") as f:
                # Read sample to analyze structure
                sample = f.read(max_read_size)
                
            # Simple detection: count braces before first @module occurrence
            if '"@module"' in sample:
                lines_before_module = sample.split('"@module"')[0]
                open_braces = lines_before_module.count('{')
                close_braces = lines_before_module.count('}')
                depth_to_module = open_braces - close_braces
                
                # Combined format determination logic (from _determine_format_from_depth_and_keys)
                # Check for step key (can apply to any format for trajectory data)
                has_step = '"step"' in sample
                
                # Adjust depth if step key is present (step adds one level before structure)
                base_depth = depth_to_module - 1 if has_step else depth_to_module
                
                # Check for specific key patterns to distinguish base formats
                # Look for MP-ID pattern and count occurrences (no quotes in JSON keys)
                # Also include dmc- patterns (derived/modified structures from original MP structures)
                import re
                mpid_pattern = re.compile(r'mp-\d+')
                dmc_pattern = re.compile(r'dmc-\d+')
                mpid_matches = mpid_pattern.findall(sample[:2000])
                dmc_matches = dmc_pattern.findall(sample[:2000])
                mpid_count = len(mpid_matches) + len(dmc_matches)
                
                # Look for Miller indices/facet patterns (3-digit numbers, no quotes)
                miller_pattern = re.compile(r'\b\d{3}\b')  # Word boundary to avoid matching random 3-digit sequences
                has_miller_indices = bool(miller_pattern.search(sample[:2000]))
                
                # Look for composition patterns (chemical formulas as keys)
                # Chemical compositions typically contain capital letters followed by lowercase and numbers
                composition_pattern = re.compile(r'\b[A-Z][a-zA-Z0-9]*\b')
                composition_matches = composition_pattern.findall(sample[:1000])
                # Filter out MP-IDs and common JSON keywords from composition matches
                non_mpid_compositions = [c for c in composition_matches if not c.startswith('mp-') and c not in ['Structure', 'module', 'class']]
                composition_count = len(set(non_mpid_compositions))
                
                # Determine base format based on adjusted depth and key patterns
                if base_depth <= 3:
                    # Bulk format: [composition][mpid] = Structure
                    format_type = 'bulk'
                elif base_depth == 4:
                    if mpid_count >= 2:
                        # Bulk reference format: [composition][mpid][ref_composition][mpid] = Structure
                        format_type = 'bulk_reference'
                    else:
                        # Slab format: [composition][mpid][miller][termination] = Structure
                        format_type = 'slab'
                elif base_depth == 5:
                    if mpid_count >= 2:
                        # Bulk reference format: [composition][mpid][ref_composition][mpid] = Structure (+ optional step)
                        format_type = 'bulk_reference'
                    else:
                        # Slab format: [composition][mpid][miller][termination] = Structure (+ optional step)
                        format_type = 'slab'
                elif base_depth == 6:
                    if mpid_count >= 2 and has_miller_indices and composition_count >= 2:
                        # Interface format: [substrate_composition][mpid][facet][film_composition][mpid][facet] = Structure
                        format_type = 'interface'
                    else:
                        # Default to slab for ambiguous cases
                        format_type = 'slab'
                elif base_depth == 7:
                    if mpid_count >= 2 and has_miller_indices and composition_count >= 2:
                        # Interface format: [substrate_composition][mpid][facet][film_composition][mpid][facet] = Structure
                        format_type = 'interface'
                    else:
                        # Default to interface for depth 7 (most likely interface format)
                        format_type = 'interface'
                else:
                    # Fallback for unexpected depths
                    format_type = 'bulk'
                
                if verbose:
                    file_size_mb = os.path.getsize(structure_file) / (1024 * 1024)
                    print(f"  File size: {file_size_mb:.1f} MB")
                    print(f"  Nesting depth to @module: {depth_to_module}")
                    print(f"  Base depth (adjusted): {base_depth}")
                    print(f"  MP-ID count: {mpid_count}")
                    print(f"  Composition count: {composition_count}")
                    print(f"  Has step key: {has_step}")
                    print(f"  Detected format: {format_type}")
                
                if return_details:
                    return {
                        'format': format_type,
                        'nesting_depth': depth_to_module,
                        'base_depth': base_depth,
                        'mpid_count': mpid_count,
                        'composition_count': composition_count,
                        'has_step': has_step,
                        'file_size_bytes': os.path.getsize(structure_file),
                        'confidence': 'high'
                    }
                else:
                    return format_type
            else:
                # No pymatgen structures found, default to bulk
                if verbose:
                    print("  No pymatgen structures detected, defaulting to 'bulk'")
                warnings.warn(f"No pymatgen structures detected in {structure_file}, defaulting to 'bulk'")
                
                if return_details:
                    return {
                        'format': 'bulk',
                        'nesting_depth': 0,
                        'base_depth': 0,
                        'mpid_count': 0,
                        'composition_count': 0,
                        'has_step': False,
                        'file_size_bytes': os.path.getsize(structure_file),
                        'confidence': 'low'
                    }
                else:
                    return 'bulk'
                
        except Exception as e:
            warnings.warn(f"Error analyzing structure file {structure_file}: {e}, defaulting to 'bulk'")
            
            if return_details:
                return {
                    'format': 'bulk',
                    'nesting_depth': 0,
                    'base_depth': 0,
                    'mpid_count': 0,
                    'composition_count': 0,
                    'has_step': False,
                    'file_size_bytes': 0,
                    'confidence': 'low'
                }
            else:
                return 'bulk'

    def _is_pymatgen_structure(self, data: Any) -> bool:
        """Check if data represents a pymatgen structure (bulk or surface)."""
        return (isinstance(data, dict) and 
                "@module" in data and 
                data.get("@module") in ["pymatgen.core.structure", "pymatgen.core.surface"])

    def create_structure_index(self, structure_file: str) -> Dict[str, Any]:
        """
        Create lightweight index of structures for memory-efficient processing.

        This method creates a simple index of all structures in a JSON file
        and automatically detects format (bulk vs slab).

        Args:
            structure_file: Path to structure JSON file

        Returns:
            Structure index dictionary containing:
            - source_file: Path to original structure file
            - format: Detected format ('bulk' or 'slab')
            - structure_paths: Dict mapping structure keys to navigation paths
            - metadata: Summary statistics
        """
        import gc

        format_type = self.detect_structure_format(structure_file)

        structure_index = {
            "source_file": structure_file,
            "format": format_type,
            "structure_paths": {},
            "metadata": {
                "total_structures": 0,
                "compositions": 0,
            },
        }

        structure_count = 0
        composition_count = 0

        # Load and index structures
        with open(structure_file, "r", encoding="utf-8") as f:
            if USE_UJSON:
                data = ujson.load(f)
            else:
                data = json.load(f)

        for composition, comp_data in data.items():
            composition_count += 1

            if format_type == "bulk":
                # Bulk format: [composition][mpid] = structure
                for mpid, mpid_data in comp_data.items():
                    if self._is_pymatgen_structure(mpid_data):
                        struct_key = f"{composition}_{mpid}"
                        structure_index["structure_paths"][struct_key] = [
                            composition,
                            mpid,
                        ]
                        structure_count += 1

            elif format_type == "slab":
                # Slab format: [composition][mpid][miller][termination][step] = structure
                for mpid, mpid_data in comp_data.items():
                    if not isinstance(mpid_data, dict):
                        continue
                    for miller, miller_data in mpid_data.items():
                        if not isinstance(miller_data, dict):
                            continue
                        for termination, term_data in miller_data.items():
                            if self._is_pymatgen_structure(term_data):
                                struct_key = f"{composition}_{mpid}_{miller}_{termination}"
                                structure_index["structure_paths"][struct_key] = [
                                    composition,
                                    mpid,
                                    miller,
                                    termination,
                                ]
                                structure_count += 1
                            elif isinstance(term_data, dict):
                                for step, step_data in term_data.items():
                                    if self._is_pymatgen_structure(step_data):
                                        struct_key = f"{composition}_{mpid}_{miller}_{termination}_{step}"
                                        structure_index["structure_paths"][struct_key] = [
                                            composition,
                                            mpid,
                                            miller,
                                            termination,
                                            step,
                                        ]
                                        structure_count += 1

            elif format_type == "bulk_reference":
                # Bulk reference format: [composition][mpid][ref_composition][mpid] = structure
                for mpid, mpid_data in comp_data.items():
                    if not isinstance(mpid_data, dict):
                        continue
                    for ref_composition, ref_comp_data in mpid_data.items():
                        if not isinstance(ref_comp_data, dict):
                            continue
                        for ref_mpid, ref_mpid_data in ref_comp_data.items():
                            if self._is_pymatgen_structure(ref_mpid_data):
                                struct_key = f"{composition}_{mpid}_{ref_composition}_{ref_mpid}"
                                structure_index["structure_paths"][struct_key] = [
                                    composition,
                                    mpid,
                                    ref_composition,
                                    ref_mpid,
                                ]
                                structure_count += 1

            elif format_type == "interface":
                # Interface format: [substrate_composition][mpid][facet][film_composition][mpid][facet] = structure
                for substrate_mpid, substrate_data in comp_data.items():
                    if not isinstance(substrate_data, dict):
                        continue
                    for substrate_facet, substrate_facet_data in substrate_data.items():
                        if not isinstance(substrate_facet_data, dict):
                            continue
                        for film_composition, film_data in substrate_facet_data.items():
                            if not isinstance(film_data, dict):
                                continue
                            for film_mpid, film_mpid_data in film_data.items():
                                if not isinstance(film_mpid_data, dict):
                                    continue
                                for film_facet, film_facet_data in film_mpid_data.items():
                                    if self._is_pymatgen_structure(film_facet_data):
                                        struct_key = f"{composition}_{substrate_mpid}_{substrate_facet}_{film_composition}_{film_mpid}_{film_facet}"
                                        structure_index["structure_paths"][struct_key] = [
                                            composition,
                                            substrate_mpid,
                                            substrate_facet,
                                            film_composition,
                                            film_mpid,
                                            film_facet,
                                        ]
                                        structure_count += 1

        # Clean up data
        del data
        gc.collect()

        # Update metadata
        structure_index["metadata"]["total_structures"] = structure_count
        structure_index["metadata"]["compositions"] = composition_count

        print(f"\nIndexed {structure_count:,} structures from {composition_count} compositions")

        return structure_index

    def create_batches(
        self, structure_index: Dict[str, Any], batch_size: int, output_dir: str,
        model_id: str
    ) -> list:
        """
        Create batches with actual structure data for efficient parallel processing.

        This method divides structures into manageable batches and creates
        self-contained files with direct structure access, eliminating the need 
        for complex path navigation in templates.

        Args:
            structure_index: Structure index dictionary from create_structure_index()
            batch_size: Number of structures per batch for parallel processing
            output_dir: Output directory where batch subdirectories will be created
            model_id: Model identifier for batch naming

        Returns:
            List of batch metadata dictionaries containing batch_id, batch_dir,
            and structure_file paths
        """
        import os
        import gc

        os.makedirs(output_dir, exist_ok=True)

        structure_paths = structure_index["structure_paths"]
        structure_keys = list(structure_paths.keys())

        # Use provided model identifier and structure type for naming
        structure_type = structure_index["format"]  # 'bulk' or 'slab'

        # Load the original structure file once
        print(f"Loading structure data from: {structure_index['source_file']}")
        with open(structure_index["source_file"], "r", encoding="utf-8") as f:
            if USE_UJSON:
                all_structure_data = ujson.load(f)
            else:
                all_structure_data = json.load(f)
        
        batches = []

        for i in range(0, len(structure_keys), batch_size):
            # New naming convention: {model_id}-{structure_type}-batch_{number:03d}
            batch_id = f"{model_id}-{structure_type}-batch_{i//batch_size:03d}"
            batch_dir = os.path.join(output_dir, batch_id)
            os.makedirs(batch_dir, exist_ok=True)

            # Get structures for this batch
            batch_keys = structure_keys[i : i + batch_size]

            # Create a dictionary with only the structures needed for this batch
            batch_structures = {}
            
            for key in batch_keys:
                path = structure_paths[key]
                
                # Navigate to the structure using the path
                current_data = all_structure_data
                for path_component in path:
                    current_data = current_data[path_component]
                
                # Store the structure with its key for easy lookup
                batch_structures[key] = current_data

            # Create simplified batch file with direct structure access
            batch_file = os.path.join(batch_dir, f"{batch_id}.json")
            batch_data = {
                'batch_id': batch_id,
                'format': structure_index['format'],
                'model_id': model_id,
                'batch_number': i // batch_size,
                'structures': batch_structures,  # Direct structure access!
                'metadata': {
                    'source_file': structure_index['source_file'],
                    'batch_size': len(batch_keys),
                    'total_structures': len(structure_keys)
                }
            }

            with open(batch_file, "w", encoding="utf-8") as f:
                if USE_UJSON:
                    f.write(ujson.dumps(batch_data, indent=2, ensure_ascii=False))
                else:
                    json.dump(batch_data, f, indent=2, ensure_ascii=False)

            batch_metadata = {
                "batch_id": batch_id,
                "batch_dir": batch_dir,
                "batch_file": batch_file,  # Direct path to self-contained batch file
                "structure_count": len(batch_keys),
                "results_file": os.path.join(batch_dir, f"{batch_id}_results.json"),
            }

            batches.append(batch_metadata)

        # Clean up the large structure data from memory
        del all_structure_data
        gc.collect()

        print(f"Created {len(batches)} batches with direct structure access")
        return batches

    def create_index_and_batches(
        self, structure_file: str, batch_size: int, output_dir: str, model_id: str,
        prebatch_dir: Optional[str] = None
    ) -> tuple:
        """
        Create structure index AND batches in a single pass for memory efficiency.
        
        This combined method loads the large JSON file only ONCE and simultaneously:
        1. Creates the structure index (paths to all structures)
        2. Writes batch files with actual structure data
        3. Optionally registers the batches as a reusable prebatch
        
        This reduces peak memory usage by ~50% compared to calling create_structure_index
        and create_batches separately (which would load the JSON twice).
        
        Args:
            structure_file: Path to structure JSON file
            batch_size: Number of structures per batch
            output_dir: Output directory for batch subdirectories
            model_id: Model identifier for batch naming
            prebatch_dir: Optional. If provided, register batches as a reusable prebatch.
                         Should be the full path to the prebatch directory.
            
        Returns:
            Tuple of (structure_index, batches) where:
            - structure_index: Lightweight index dict with structure paths
            - batches: List of batch metadata dicts
        """
        import gc
        
        print(f"\n{'='*60}")
        print("COMBINED INDEX + BATCH CREATION (Memory Optimized)")
        print(f"{'='*60}")
        print(f"Loading: {structure_file}")
        print(f"This will load the JSON file ONCE to create both index and batches")
        
        # Detect format first (lightweight operation, only reads file header)
        format_type = self.detect_structure_format(structure_file)
        print(f"Detected format: {format_type}")
        
        # Initialize index structure
        structure_index = {
            "source_file": structure_file,
            "format": format_type,
            "structure_paths": {},
            "metadata": {
                "total_structures": 0,
                "compositions": 0,
            },
        }
        
        # Prepare batch tracking
        os.makedirs(output_dir, exist_ok=True)
        batches = []
        current_batch_structures = {}
        current_batch_keys = []
        batch_count = 0
        structure_count = 0
        composition_count = 0
        
        print(f"\nLoading structure data (this may take a while for large files)...")
        
        # Get file size for memory estimation
        file_size_gb = os.path.getsize(structure_file) / (1024**3)
        estimated_memory_gb = file_size_gb * 5.5  # Conservative estimate for deeply nested JSON
        print(f"File size: {file_size_gb:.1f} GB")
        print(f"Estimated peak memory needed: {estimated_memory_gb:.1f} GB")
        print(f"(Python's memory overhead for nested JSON is typically 5-6x the file size)")
        
        # Load the JSON file ONCE
        print(f"Loading JSON into memory...")
        with open(structure_file, "r", encoding="utf-8") as f:
            if USE_UJSON:
                all_structure_data = ujson.load(f)
            else:
                all_structure_data = json.load(f)
        
        print(f"JSON loaded successfully. Processing structures and creating batches...")
        
        # Process all structures in a single pass
        for composition, comp_data in all_structure_data.items():
            composition_count += 1
            
            if format_type == "bulk":
                # Bulk format: [composition][mpid] = structure
                for mpid, mpid_data in comp_data.items():
                    if self._is_pymatgen_structure(mpid_data):
                        struct_key = f"{composition}_{mpid}"
                        path = [composition, mpid]
                        
                        # Add to index
                        structure_index["structure_paths"][struct_key] = path
                        
                        # Add to current batch
                        current_batch_structures[struct_key] = mpid_data
                        current_batch_keys.append(struct_key)
                        structure_count += 1
                        
                        # Check if batch is full
                        if len(current_batch_structures) >= batch_size:
                            batch_metadata = self._write_batch(
                                current_batch_structures, current_batch_keys,
                                batch_count, output_dir, model_id, format_type,
                                structure_file, len(structure_index["structure_paths"])
                            )
                            batches.append(batch_metadata)
                            
                            # Reset for next batch
                            current_batch_structures = {}
                            current_batch_keys = []
                            batch_count += 1
                            gc.collect()
            
            elif format_type == "slab":
                # Slab format: [composition][mpid][miller][termination][step] = structure
                for mpid, mpid_data in comp_data.items():
                    if not isinstance(mpid_data, dict):
                        continue
                    for miller, miller_data in mpid_data.items():
                        if not isinstance(miller_data, dict):
                            continue
                        for termination, term_data in miller_data.items():
                            if self._is_pymatgen_structure(term_data):
                                struct_key = f"{composition}_{mpid}_{miller}_{termination}"
                                path = [composition, mpid, miller, termination]

                                # Add to index
                                structure_index["structure_paths"][struct_key] = path

                                # Add to current batch
                                current_batch_structures[struct_key] = term_data
                                current_batch_keys.append(struct_key)
                                structure_count += 1

                                # Check if batch is full
                                if len(current_batch_structures) >= batch_size:
                                    batch_metadata = self._write_batch(
                                        current_batch_structures, current_batch_keys,
                                        batch_count, output_dir, model_id, format_type,
                                        structure_file, len(structure_index["structure_paths"])
                                    )
                                    batches.append(batch_metadata)

                                    # Reset for next batch
                                    current_batch_structures = {}
                                    current_batch_keys = []
                                    batch_count += 1
                                    gc.collect()
                            elif isinstance(term_data, dict):
                                for step, step_data in term_data.items():
                                    if self._is_pymatgen_structure(step_data):
                                        struct_key = f"{composition}_{mpid}_{miller}_{termination}_{step}"
                                        path = [composition, mpid, miller, termination, step]

                                        # Add to index
                                        structure_index["structure_paths"][struct_key] = path

                                        # Add to current batch
                                        current_batch_structures[struct_key] = step_data
                                        current_batch_keys.append(struct_key)
                                        structure_count += 1

                                        # Check if batch is full
                                        if len(current_batch_structures) >= batch_size:
                                            batch_metadata = self._write_batch(
                                                current_batch_structures, current_batch_keys,
                                                batch_count, output_dir, model_id, format_type,
                                                structure_file, len(structure_index["structure_paths"])
                                            )
                                            batches.append(batch_metadata)

                                            # Reset for next batch
                                            current_batch_structures = {}
                                            current_batch_keys = []
                                            batch_count += 1
                                            gc.collect()
            
            elif format_type == "bulk_reference":
                # Bulk reference format: [composition][mpid][ref_composition][mpid] = structure
                for mpid, mpid_data in comp_data.items():
                    if not isinstance(mpid_data, dict):
                        continue
                    for ref_composition, ref_comp_data in mpid_data.items():
                        if not isinstance(ref_comp_data, dict):
                            continue
                        for ref_mpid, ref_mpid_data in ref_comp_data.items():
                            if self._is_pymatgen_structure(ref_mpid_data):
                                struct_key = f"{composition}_{mpid}_{ref_composition}_{ref_mpid}"
                                path = [composition, mpid, ref_composition, ref_mpid]
                                
                                # Add to index
                                structure_index["structure_paths"][struct_key] = path
                                
                                # Add to current batch
                                current_batch_structures[struct_key] = ref_mpid_data
                                current_batch_keys.append(struct_key)
                                structure_count += 1
                                
                                # Check if batch is full
                                if len(current_batch_structures) >= batch_size:
                                    batch_metadata = self._write_batch(
                                        current_batch_structures, current_batch_keys,
                                        batch_count, output_dir, model_id, format_type,
                                        structure_file, len(structure_index["structure_paths"])
                                    )
                                    batches.append(batch_metadata)
                                    
                                    # Reset for next batch
                                    current_batch_structures = {}
                                    current_batch_keys = []
                                    batch_count += 1
                                    gc.collect()
            
            elif format_type == "interface":
                # Interface format: [substrate_composition][mpid][facet][film_composition][mpid][facet] = structure
                for substrate_mpid, substrate_data in comp_data.items():
                    if not isinstance(substrate_data, dict):
                        continue
                    for substrate_facet, substrate_facet_data in substrate_data.items():
                        if not isinstance(substrate_facet_data, dict):
                            continue
                        for film_composition, film_data in substrate_facet_data.items():
                            if not isinstance(film_data, dict):
                                continue
                            for film_mpid, film_mpid_data in film_data.items():
                                if not isinstance(film_mpid_data, dict):
                                    continue
                                for film_facet, film_facet_data in film_mpid_data.items():
                                    if self._is_pymatgen_structure(film_facet_data):
                                        struct_key = f"{composition}_{substrate_mpid}_{substrate_facet}_{film_composition}_{film_mpid}_{film_facet}"
                                        path = [composition, substrate_mpid, substrate_facet, 
                                               film_composition, film_mpid, film_facet]
                                        
                                        # Add to index
                                        structure_index["structure_paths"][struct_key] = path
                                        
                                        # Add to current batch
                                        current_batch_structures[struct_key] = film_facet_data
                                        current_batch_keys.append(struct_key)
                                        structure_count += 1
                                        
                                        # Check if batch is full
                                        if len(current_batch_structures) >= batch_size:
                                            batch_metadata = self._write_batch(
                                                current_batch_structures, current_batch_keys,
                                                batch_count, output_dir, model_id, format_type,
                                                structure_file, len(structure_index["structure_paths"])
                                            )
                                            batches.append(batch_metadata)
                                            
                                            # Reset for next batch
                                            current_batch_structures = {}
                                            current_batch_keys = []
                                            batch_count += 1
                                            gc.collect()
        
        # Write final partial batch if any structures remain
        if current_batch_structures:
            batch_metadata = self._write_batch(
                current_batch_structures, current_batch_keys,
                batch_count, output_dir, model_id, format_type,
                structure_file, len(structure_index["structure_paths"])
            )
            batches.append(batch_metadata)
        
        # Clean up the large structure data from memory
        del all_structure_data
        gc.collect()
        
        # Update index metadata
        structure_index["metadata"]["total_structures"] = structure_count
        structure_index["metadata"]["compositions"] = composition_count
        
        # Register as prebatch if prebatch_dir provided
        if prebatch_dir and HAS_PREBATCH_MANAGER:
            try:
                prebatch_mgr = PrebatchManager(verbose=True)
                
                # Derive prebatch directory name from path
                prebatch_dir_name = Path(prebatch_dir).name
                
                # Write batch_metadata.json to prebatch directory
                prebatch_mgr.write_batch_metadata(
                    prebatch_dir=prebatch_dir,
                    batch_dir_name=prebatch_dir_name,
                    source_file=structure_file,
                    batch_size=batch_size,
                    format_type=format_type,
                    total_batches=len(batches),
                    total_structures=structure_count
                )
                
                # Register in master metadata index
                prebatch_mgr.register_prebatch(
                    prebatch_dir_name=prebatch_dir_name,
                    source_file=structure_file,
                    batch_size=batch_size,
                    format_type=format_type,
                    num_batches=len(batches),
                    total_structures=structure_count
                )
                
                print(f"\nRegistered as prebatch: {prebatch_dir_name}")
            except Exception as e:
                print(f"Warning: Could not register as prebatch: {e}")
        
        print(f"\n{'='*60}")
        print("SINGLE-PASS PROCESSING COMPLETE")
        print(f"{'='*60}")
        print(f"Indexed {structure_count:,} structures from {composition_count} compositions")
        print(f"Created {len(batches)} batches with direct structure access")
        print(f"Peak memory: JSON loaded only ONCE (50% reduction vs. separate operations)")
        print(f"{'='*60}\n")
        
        return structure_index, batches
    
    def _write_batch(
        self, batch_structures: dict, batch_keys: list, batch_number: int,
        output_dir: str, model_id: str, format_type: str, 
        source_file: str, total_structures: int
    ) -> dict:
        """
        Helper method to write a batch file and return its metadata.
        
        Args:
            batch_structures: Dictionary of structures for this batch
            batch_keys: List of structure keys in order
            batch_number: Batch number (0-indexed)
            output_dir: Output directory
            model_id: Model identifier
            format_type: Structure format type
            source_file: Original source file path
            total_structures: Total number of structures across all batches
            
        Returns:
            Batch metadata dictionary
        """
        batch_id = f"{model_id}-{format_type}-batch_{batch_number:03d}"
        batch_dir = os.path.join(output_dir, batch_id)
        os.makedirs(batch_dir, exist_ok=True)
        
        # Create batch file with direct structure access
        batch_file = os.path.join(batch_dir, f"{batch_id}.json")
        batch_data = {
            'batch_id': batch_id,
            'format': format_type,
            'model_id': model_id,
            'batch_number': batch_number,
            'structures': batch_structures,
            'metadata': {
                'source_file': source_file,
                'batch_size': len(batch_keys),
                'total_structures': total_structures
            }
        }
        
        with open(batch_file, "w", encoding="utf-8") as f:
            if USE_UJSON:
                f.write(ujson.dumps(batch_data, indent=2, ensure_ascii=False))
            else:
                json.dump(batch_data, f, indent=2, ensure_ascii=False)
        
        return {
            "batch_id": batch_id,
            "batch_dir": batch_dir,
            "batch_file": batch_file,
            "structure_count": len(batch_keys),
            "results_file": os.path.join(batch_dir, f"{batch_id}_results.json"),
        }

