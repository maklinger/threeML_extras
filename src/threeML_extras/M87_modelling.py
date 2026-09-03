import numpy as np
from threeML import TbAbs, Powerlaw
from M87data.threeMLPlugins.ICM18_table_model import ICM18TableModel

def sync_parameter(new_par, ref_par):
    """Sync bounds and prior from ref_par to new_par."""
    new_par.fix = ref_par.fix
    new_par.min_value = ref_par.min_value
    new_par.max_value = ref_par.max_value
    new_par.delta     = ref_par.delta
    if ref_par.has_prior():
        new_par.prior = ref_par.prior

def make_component_models(tbabs_gal_ref, tbabs_core_ref, 
                          powerlaw_core_ref, powerlaw_hst1_ref, 
                          powerlaw_jet_ref, icm_table_model_ref):
    """Create fresh model instances with all parameters linked to reference."""
    
    # Fresh instances
    tbabs_gal_  = TbAbs()
    tbabs_core_ = TbAbs()
    icm_table_  = ICM18TableModel()  
    # icm_table_.norm.fix = True
    pl_core_    = Powerlaw()
    pl_hst1_    = Powerlaw()
    pl_jet_     = Powerlaw()

    # Build models
    icm_model_  = tbabs_gal_  * icm_table_
    core_model_ = tbabs_gal_  * tbabs_core_ * pl_core_
    hst1_model_ = tbabs_gal_  * pl_hst1_
    jet_model_  = tbabs_gal_  * pl_jet_

    # Store links to apply after model construction
    links = [
        # (new_param, reference_param)
        (tbabs_gal_.NH,   tbabs_gal_ref.NH),
        (tbabs_core_.NH,  tbabs_core_ref.NH),
        (pl_core_.index,  powerlaw_core_ref.index),
        (pl_core_.K,      powerlaw_core_ref.K),
        (pl_hst1_.index,  powerlaw_hst1_ref.index),
        (pl_hst1_.K,      powerlaw_hst1_ref.K),
        (pl_jet_.index,   powerlaw_jet_ref.index),
        (pl_jet_.K,       powerlaw_jet_ref.K),
        (icm_table_.norm, icm_table_model_ref.norm)
    ]
    for new_par, ref_par in links:
        sync_parameter(new_par, ref_par)

    return icm_model_, core_model_, hst1_model_, jet_model_, links
