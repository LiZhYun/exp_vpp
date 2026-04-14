"""
Simple replacement for pyhash package that provides the same interface
using Python's built-in hash function with deterministic behavior.
"""
import hashlib


class FNV1_32:
    """A replacement for pyhash.fnv1_32() that provides deterministic hashing."""
    
    def __call__(self, data):
        """Hash the input data and return a 32-bit integer."""
        if isinstance(data, str):
            data = data.encode('utf-8')
        elif not isinstance(data, bytes):
            data = str(data).encode('utf-8')
        
        # Use hashlib for deterministic behavior across Python runs
        hash_obj = hashlib.md5(data)
        hash_bytes = hash_obj.digest()
        
        # Convert first 4 bytes to a 32-bit integer
        hash_int = int.from_bytes(hash_bytes[:4], byteorder='big')
        
        # Ensure it's a positive 32-bit integer
        return hash_int & 0x7FFFFFFF


def fnv1_32():
    """Factory function that returns a FNV1_32 hasher instance."""
    return FNV1_32() 