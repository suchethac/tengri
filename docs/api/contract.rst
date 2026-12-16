Cross-component contract
========================

Tengri's forward model is built from a list of :class:`SEDComponent`
adapters. Each component declares — at construction time, in pure
metadata — the named cross-component quantities it *publishes* into
:attr:`PipelineState.derived` and the keys it *requires* from upstream
producers. The orchestrator validates this contract once at
:func:`tengri.forward.build_components` time, before any JIT trace,
catching renames, units drift, missing publishers, duplicate
publishers, and out-of-order dependencies.

This page is the API reference for the types involved.

Derived-data types
------------------

DerivedKey
~~~~~~~~~~

.. autoclass:: tengri.DerivedKey
   :members:
   :show-inheritance:

DerivedState
~~~~~~~~~~~~


.. autoclass:: tengri.protocols.DerivedState
   :members:
   :show-inheritance:

ComponentIOError
~~~~~~~~~~~~~~~~


.. autoexception:: tengri.protocols.ComponentIOError
   :members:
   :show-inheritance:

Orchestrator helpers
--------------------

These run once at :func:`build_components` time. They are not on the
hot JIT-traced path and are intended for advanced users who construct
their own component lists or write new physics modules.

validate_pipeline
~~~~~~~~~~~~~~~~~

.. autofunction:: tengri.forward.orchestrator.validate_pipeline

topological_sort
~~~~~~~~~~~~~~~~

.. autofunction:: tengri.forward.orchestrator.topological_sort

merge_declared_parameters
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: tengri.forward.orchestrator.merge_declared_parameters

run_components
~~~~~~~~~~~~~~

.. autofunction:: tengri.forward.orchestrator.run_components

Extending the pipeline
----------------------

Subclassing :class:`~tengri.SEDModelComponent` is the recommended way to add
a physics block: it registers the component for ``SEDModel.build`` dispatch
and discovers its parameters in one step. ``register_component``
is the narrower seam for a class that cannot take that base — it wires up
parameter discovery only.

.. autofunction:: tengri.register_component

``parse_groups`` is the translator underneath the nested-dict grammar,
turning the group dicts accepted by :meth:`tengri.SEDModel.build` into a
:class:`~tengri.Parameters` spec. Call it directly to inspect what a set of
group dicts resolves to without building a model.

.. autofunction:: tengri.parse_groups
