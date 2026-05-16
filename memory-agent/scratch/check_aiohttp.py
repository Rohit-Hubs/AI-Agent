import aiohttp
try:
    print(f"aiohttp version: {aiohttp.__version__}")
    print(f"ClientConnectorDNSError: {aiohttp.ClientConnectorDNSError}")
except AttributeError as e:
    print(f"Error: {e}")
    # Check if it's nested elsewhere
    try:
        from aiohttp.client_exceptions import ClientConnectorDNSError
        print(f"Found in client_exceptions: {ClientConnectorDNSError}")
    except ImportError:
        print("Not found in client_exceptions either")
