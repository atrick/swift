// RUN: %target-typecheck-verify-swift -enable-experimental-feature Lifetimes \
// RUN:   -enable-experimental-feature CoroutineAccessors

// REQUIRES: swift_feature_Lifetimes
// REQUIRES: swift_feature_CoroutineAccessors

// rdar://192737567: the lifetime dependencies of an overriding coroutine
// accessor must match the overridden accessor. With CoroutineAccessors, '_read'
// is the same accessor kind as 'yielding borrow', so the checking is tested with
// 'yielding borrow' only. '_read' is tested in lifetime_depend_override.swift.
// Diagnostics name the accessor by its spelling.

struct NE: ~Escapable {
  @_lifetime(immortal) init() {}
}

class Base {
  var readSpelling: NE {
    @_lifetime(borrow self) _read { yield NE() } // expected-note {{overridden declaration is here}}
  }

  // The dependence target of a coroutine accessor is its yielded value.
  subscript(yielding ne: NE) -> NE {
    @_lifetime(borrow self) yielding borrow { yield NE() } // expected-note {{overridden declaration is here}}
  }

  var yieldingFewer: NE {
    @_lifetime(borrow self) yielding borrow { yield NE() } // expected-note {{overridden declaration is here}}
  }

  var yieldingMatching: NE {
    @_lifetime(borrow self) yielding borrow { yield NE() }
  }
}

class Derived: Base {
  override var readSpelling: NE {
    @_lifetime(immortal) _read { yield NE() } // expected-error {{_read accessor for property 'readSpelling' has a lifetime dependence that does not match the overridden declaration}}
  }

  override subscript(yielding ne: NE) -> NE {
    @_lifetime(borrow self, copy ne) yielding borrow { yield ne } // expected-error {{yielding borrow accessor for subscript 'subscript(yielding:)' has a lifetime dependence that does not match the overridden declaration}}
  }

  override var yieldingFewer: NE {
    @_lifetime(immortal) yielding borrow { yield NE() } // expected-error {{yielding borrow accessor for property 'yieldingFewer' has a lifetime dependence that does not match the overridden declaration}}
  }

  override var yieldingMatching: NE {
    @_lifetime(borrow self) yielding borrow { yield NE() }
  }
}
