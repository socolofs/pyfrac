:html_theme.sidebar_secondary.remove: true

.. template taken from Scipy

.. module:: pyfrac

********************
PyFrac documentation
********************

**Date**: |today| **Version**: |version|

**Useful links**:
`TAMOC <https://github.com/socolofs/tamoc>`__ |

**PyFrac** is a Python package to simulate petroleum transport through 
subsurface fractures.  It relies on equations-of-state from the Texas A&M Oil spill / outfall Calculator (TAMOC) and includes, steady-state and unsteady hydraulic models and fate and transport modeling. 

.. grid:: 1 1 2 2
    :gutter: 2 3 4 4

    .. grid-item-card::
        :img-top: _static/index_user_guide.svg
        :text-align: center

        **User guide**
        ^^^

        The user guide provides in-depth information on 
        using the PyFrac package to perform simulations of hydrocarbon
        transport through subsurface fractures.

        +++

        .. button-ref:: user_guide
            :color: secondary
            :click-parent:

            To the user guide

    .. grid-item-card::
        :img-top: _static/index_api.svg
        :text-align: center

        **API reference**
        ^^^

        The reference guide contains a detailed description of
        the PyFrac API. The reference describes how the methods work and 
        which parameters can be used. It assumes that you have an
        understanding of the key concepts.

        +++

        .. button-ref:: wellctrl-api
            :color: secondary
            :click-parent:

            To the reference guide

.. toctree::
   :maxdepth: 1
   :hidden:

   User Guide <tutorial/index>
   API reference <reference/index>
   Installing <setup>
   Release notes <release>
